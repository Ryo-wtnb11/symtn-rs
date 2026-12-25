//! The grouped GEMM on the caller's CUDA engine: every small job of one core
//! contraction step in one launch, on tenferro's own stream through the
//! public raw session.
//!
//! Why a symtn kernel and not cuBLAS's grouped GEMM: cuBLAS exports
//! `gemmGroupedBatched` for real payloads only, so complex payloads would
//! need TensorKit#611's 1m embedding (an expansion kernel, an expanded
//! workspace and a separate complex-β pass) plus a per-call upload of absolute
//! pointer arrays. This kernel takes the operand bases as arguments and the
//! job offsets from a table uploaded once per plan, covers every dtype, the
//! per-job coefficient and the member axis, and keeps one thread per output
//! element, so a replay is bitwise reproducible.
//!
//! The kernel has its own module, apart from the move kernel's, so its tile
//! registers never lower the occupancy of a move launch. Its only `unsafe` is
//! the launch call, documented with the invariant that makes it sound.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;
use crate::cuda_gemm_table::{CudaGemmBounds, CudaGemmTableHost};

const OP: &str = "symtn_grouped_gemm";

/// The grouped GEMM's source; its entries are indexed by
/// [`CudaScalar::OPERAND_SLOT`].
pub(super) struct GroupedGemmKernel;

impl KernelSource for GroupedGemmKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_grouped_gemm.cu";
    const SOURCE: &'static str = include_str!("grouped_gemm.cu");
    const ENTRIES: &'static [&'static str] = &[
        "symtn_gemm_f32",
        "symtn_gemm_f64",
        "symtn_gemm_c32",
        "symtn_gemm_c64",
    ];
}

fn runtime_error(message: String) -> tenferro_tensor::Error {
    raw_session::runtime_error(OP, message)
}

/// A [`CudaGemmTableHost`] uploaded to one engine: an `I64` device tensor and
/// the host summary its launches check operands against.
pub struct CudaGemmTable {
    tensor: Tensor,
    words: usize,
    tiles: u32,
    bounds: CudaGemmBounds,
}

impl CudaGemmTable {
    /// Uploads `host` (one transfer and one device allocation, counted in
    /// [`cuda_transfer_stats`]); `None` for a table that launches nothing.
    pub fn upload(
        ctx: &CudaDenseContext,
        host: &CudaGemmTableHost,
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
            tiles: host.tiles(),
            bounds: host.bounds(),
        }))
    }

    /// Device bytes the table holds.
    pub fn device_bytes(&self) -> usize {
        self.words.saturating_mul(std::mem::size_of::<i64>())
    }
}

/// How a launch addresses `count` members: member `i` of each operand starts
/// `i · stride` elements after the first, strides in the order lhs, rhs, dst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGemmMembers {
    pub count: usize,
    pub strides: [usize; 3],
}

/// The buffers one launch reads and writes; `members` is `None` for one
/// member.
pub struct CudaGemmOperands<'a> {
    pub lhs: &'a CudaDenseStorage,
    pub rhs: &'a CudaDenseStorage,
    pub dst: &'a mut CudaDenseStorage,
    pub members: Option<CudaGemmMembers>,
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `grouped_gemm.cu` (pointers as `u64`, four `i64`, two payload scalars and
/// two `int`s, with C alignment on both sides).
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmArgs<D> {
    a: u64,
    b: u64,
    c: u64,
    table: u64,
    members: i64,
    stride_a: i64,
    stride_b: i64,
    stride_c: i64,
    alpha: D,
    beta: D,
    beta_mode: i32,
    alpha_zero: i32,
}

/// The extent `count` members at `stride` need from an operand whose member
/// needs `bound`: `(count - 1)·stride + bound`, or nothing when `bound` is 0.
pub(super) fn member_extent(
    bound: usize,
    stride: usize,
    count: usize,
) -> Result<usize, DenseError> {
    if bound == 0 {
        return Ok(0);
    }
    (count - 1)
        .checked_mul(stride)
        .and_then(|span| span.checked_add(bound))
        .ok_or(DenseError::OutOfBounds)
}

/// Every job of `table` on the context's stream, in one launch:
/// `dst[c] = α′·op(lhs[a])·op(rhs[b]) + β·dst[c]` per job and member, where
/// `α′` is `α` scaled by the job's coefficient in the payload's real lane
/// (the Host's `scale_by_coefficient`). `Overwrite` never reads the
/// destination. A zero `alpha` (IEEE comparison) or a job with `k = 0` reads
/// no operand and writes `β·dst`: zeros under `Overwrite`, nothing under
/// `Accumulate`.
///
/// Every check runs before the launch, so a rejected call leaves every
/// operand untouched: the operands' dtype, their engine, and their lengths
/// against the table's bounds at every member. Distinct jobs must write
/// disjoint destination ranges, the caller's obligation stated on
/// [`CudaGemmTableHost::build`]; distinct members are disjoint because the
/// destination stride is checked to be at least one member's bound. Each
/// launch counts one `grouped_gemm_launches` in [`cuda_transfer_stats`]; zero
/// members launch nothing.
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`], [`DenseError::OutOfBounds`] (an operand
/// shorter than its members' bounds, overlapping destination members, or an
/// extent that overflows), and [`DenseError::Backend`] for a foreign buffer,
/// a failed compile, load or launch.
#[allow(unsafe_code)]
pub fn cuda_grouped_gemm_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaGemmTable,
    operands: CudaGemmOperands<'_>,
    alpha: D,
    beta: CudaRegionBeta<D>,
) -> Result<(), DenseError> {
    let CudaGemmOperands {
        lhs,
        rhs,
        dst,
        members,
    } = operands;
    for operand in [lhs, rhs, &*dst] {
        ensure_payload_dtype::<D>(OP, operand)?;
        ctx.ensure_owns(OP, std::slice::from_ref(&operand))?;
    }
    let CudaGemmMembers { count, strides } = members.unwrap_or(CudaGemmMembers {
        count: 1,
        strides: [0; 3],
    });
    if count == 0 {
        return Ok(());
    }
    let bounds = table.bounds;
    if count > 1 && strides[2] < bounds.dst {
        return Err(DenseError::OutOfBounds);
    }
    for (operand, bound, stride) in [
        (lhs, bounds.lhs, strides[0]),
        (rhs, bounds.rhs, strides[1]),
        (&*dst, bounds.dst, strides[2]),
    ] {
        if operand.len() < member_extent(bound, stride, count)? {
            return Err(DenseError::OutOfBounds);
        }
    }
    let word = |value: usize| i64::try_from(value).map_err(|_| DenseError::OutOfBounds);
    let (members, stride_a, stride_b, stride_c) = (
        word(count)?,
        word(strides[0])?,
        word(strides[1])?,
        word(strides[2])?,
    );
    // The grid's y-dimension is at most 65535; the kernel strides over the
    // rest of the members.
    let grid_y = u32::try_from(count.min(65_535)).unwrap_or(65_535);
    let (beta_mode, beta) = match beta {
        CudaRegionBeta::Overwrite => (0, D::ZERO),
        CudaRegionBeta::Accumulate => (1, D::ONE),
        CudaRegionBeta::Scale(beta) => (2, beta),
    };
    let capability = capability(ctx);
    let table_tensor = &table.tensor;
    let tiles = table.tiles;
    let dst = &*dst;
    fn typed<D: CudaScalar>(storage: &CudaDenseStorage) -> TfResult<&TypedTensor<D>> {
        D::typed(&storage.tensor).ok_or_else(|| runtime_error("payload dtype".into()))
    }
    in_session(ctx, OP, |session| {
        let module = session.resource(|| KernelModule::<GroupedGemmKernel>::load(capability))?;
        let table_typed = table_tensor
            .as_typed::<i64>()
            .ok_or_else(|| runtime_error("the GEMM table is not i64".into()))?;
        let mut args = GemmArgs {
            a: session.tensor(typed::<D>(lhs)?)?.raw_ptr() as u64,
            b: session.tensor(typed::<D>(rhs)?)?.raw_ptr() as u64,
            c: session.tensor_mut(typed::<D>(dst)?)?.raw_ptr() as u64,
            table: session.tensor(table_typed)?.raw_ptr() as u64,
            members,
            stride_a,
            stride_b,
            stride_c,
            alpha,
            beta,
            beta_mode,
            alpha_zero: i32::from(alpha == D::ZERO),
        };
        let mut params = [(&mut args as *mut GemmArgs<D>).cast::<c_void>()];
        // SAFETY: the function is entry `D::OPERAND_SLOT` of this engine's
        // grouped GEMM module (the resource store is per engine, and the raw
        // scope makes its context current); `params` holds one pointer to a
        // `GemmArgs<D>`, the layout of that entry's `Args<T>`, alive for this
        // call. Every address in it is a registered allocation of this runtime
        // (`Session::tensor`/`tensor_mut`). The kernel reads the table within
        // its words and each operand within the per-member footprints the
        // table builder proved, which this function checked against the
        // operand lengths at every member; it writes only the destination.
        // No element is written by two threads: within one job each output
        // element is one thread's, across jobs by the caller's obligation on
        // `CudaGemmTableHost::build` (symtn's one caller is the product
        // executor of symtn-operations, whose lists are the core step of a
        // contraction plan, disjoint by the plan's compile, and the products
        // of a polar decomposition, each into the factor block of its own
        // coupled sector), and across
        // members because the destination stride is at least one member's
        // bound (checked above). The stream is the session's own, so every
        // operand outlives the work (tenferro frees in stream order).
        unsafe {
            nvrtc_module::launch(
                OP,
                module.function(D::OPERAND_SLOT),
                (tiles, grid_y, 1),
                0,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    })?;
    record(|stats| stats.grouped_gemm_launches += 1);
    Ok(())
}
