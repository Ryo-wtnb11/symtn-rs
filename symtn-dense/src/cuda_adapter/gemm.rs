//! The device GEMM seam: one cuBLAS call per job, straight on the operands'
//! device buffers at their offsets, on tenferro's stream through the public
//! raw session.
//!
//! Why not tenferro's `dot_general` on views: for an offset view it
//! materializes each operand and a zero-filled scratch output and copies the
//! result back, five submissions per GEMM where TensorKit's `mul!` per
//! coupled block issues one vendor call on the block views. The raw session
//! hands out device addresses, so the seam addresses the blocks in place.
//!
//! The cuBLAS handle is symtn's own, one per engine in tenferro's
//! vendor-resource store (`Session::resource`): tenferro's own `Cublas` is
//! doc-hidden and takes no operand offset. The batched LU (`batched_lu.rs`) shares it.
//! The handle's internal workspace is
//! cuBLAS-owned, outside tenferro's pool, and fixed per engine. cuBLAS is
//! reached only through tenferro's re-export
//! (`tenferro_gpu::cuda::cudarc::cublas`), so it is the binding tenferro
//! itself links, through the 32-bit GEMM entry points tenferro's own
//! `Cublas` resolves plus `cublas<t>scal_v2`, which every cuBLAS exports.
//!
//! `unsafe` code here is confined to the handle (its creation in
//! `CublasHandle::create`, its configuration, its destruction in `Drop`, its
//! `Send`/`Sync` impls), the submissions (`submit`, `submit_scale`) and the
//! device zero fill (`fill_zero`, `cuMemsetD8Async`), each documented with
//! the invariant that makes it sound.

use std::mem::MaybeUninit;

use tenferro_gpu::cuda::cudarc::cublas::sys as cublas;

use super::raw_session::{in_session, runtime_error, RetainedContext, TfResult};
use super::*;

const OP: &str = "cuda_matmul";
const BATCHED_OP: &str = "cuda_gemm_batched";

/// Column-major matrix GEMM over device buffer regions:
/// `dst[dst_offset..][rows x cols] = lhs_part * rhs_part` (overwrite).
#[allow(clippy::too_many_arguments)]
pub fn cuda_matmul_region_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    lhs: &CudaDenseStorage,
    lhs_offset: usize,
    rhs: &CudaDenseStorage,
    rhs_offset: usize,
    rows: usize,
    contracted: usize,
    cols: usize,
) -> Result<(), DenseError> {
    cuda_gemm_region_into::<D>(
        ctx,
        dst,
        dst_offset,
        rows,
        lhs,
        lhs_offset,
        rows,
        rhs,
        rhs_offset,
        contracted,
        rows,
        contracted,
        cols,
        D::ONE,
        D::ZERO,
    )
}
/// General column-major GEMM over device buffer regions with explicit
/// per-operand offsets and leading dimensions, plus scaling:
/// `dst_region[m x n] = alpha * lhs_region[m x k] * rhs_region[k x n]
///  + beta * dst_region`.
///
/// One cuBLAS GEMM on the regions in place, on the engine's stream. `beta = 0`
/// (either sign) overwrites without reading the destination. `alpha = 0` (an
/// IEEE comparison, either sign) and `k = 0` write `beta · dst` without
/// reading the operands, as BLAS and the Host do: in place with no upload
/// or allocation (a zero fill at `beta = 0`, one `cublas<t>scal` at another
/// `beta ≠ 1`) when the destination is compact, else through
/// [`cuda_region_scale`]; an empty `m` or `n` submits nothing. A leading
/// dimension below its region's row count where a second column exists, or a
/// size above `i32::MAX`, is [`DenseError::Unsupported`]: the region is not a
/// BLAS matrix, and nothing is copied to make it one. Every check runs before
/// any device work.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gemm_region_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    dst_ld: usize,
    lhs: &CudaDenseStorage,
    lhs_offset: usize,
    lhs_ld: usize,
    rhs: &CudaDenseStorage,
    rhs_offset: usize,
    rhs_ld: usize,
    m: usize,
    k: usize,
    n: usize,
    alpha: D,
    beta: D,
) -> Result<(), DenseError> {
    cuda_gemm_region_strided_into::<D>(
        ctx,
        dst,
        dst_offset,
        dst_ld,
        lhs,
        lhs_offset,
        [1, lhs_ld],
        false,
        rhs,
        rhs_offset,
        [1, rhs_ld],
        false,
        m,
        k,
        n,
        alpha,
        beta,
    )
}
/// GEMM over logical matrix views of packed parent regions. `Adjoint` changes
/// the two strides and carries conjugation metadata without creating a
/// transposed or conjugated payload: for a complex payload it is cuBLAS's
/// `C` operand, and for a real one `T`. Semantics and errors are those of
/// [`cuda_gemm_region_into`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cuda_gemm_region_with_ops_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    lhs: &CudaDenseStorage,
    lhs_offset: usize,
    rhs: &CudaDenseStorage,
    rhs_offset: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_op: MatrixOp,
    rhs_op: MatrixOp,
    alpha: D,
    beta: D,
) -> Result<(), DenseError> {
    let (lhs_strides, lhs_conj) = cuda_operand_view(lhs_op, m, k);
    let (rhs_strides, rhs_conj) = cuda_operand_view(rhs_op, k, n);
    cuda_gemm_region_strided_into::<D>(
        ctx,
        dst,
        dst_offset,
        m,
        lhs,
        lhs_offset,
        lhs_strides,
        lhs_conj,
        rhs,
        rhs_offset,
        rhs_strides,
        rhs_conj,
        m,
        k,
        n,
        alpha,
        beta,
    )
}

/// A BLAS operand orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlasOp {
    N,
    T,
    C,
}

/// The BLAS `(op, ld)` that reads the `shape` matrix at element
/// `i·strides[0] + j·strides[1]`, conjugated when `conj` (a complex payload's
/// adjoint): `N` reads a column-major `shape[0] x shape[1]` matrix, `T` and
/// `C` a column-major `shape[1] x shape[0]` one. A stride of an extent-1 axis
/// is never used, so it does not constrain the result; the leading dimension
/// is then the smallest BLAS admits. `None` when no orientation reads the
/// region (non-unit inner stride, or overlapping columns). Extents must be
/// nonzero.
pub(super) fn blas_operand(
    shape: [usize; 2],
    strides: [usize; 2],
    conj: bool,
) -> Option<(BlasOp, usize)> {
    let [rows, cols] = shape;
    let [row_stride, col_stride] = strides;
    let plain = (rows == 1 || row_stride == 1)
        .then_some(if cols == 1 { rows } else { col_stride })
        .filter(|&ld| ld >= rows);
    let transposed = (cols == 1 || col_stride == 1)
        .then_some(if rows == 1 { cols } else { row_stride })
        .filter(|&ld| ld >= cols);
    if conj {
        return transposed.map(|ld| (BlasOp::C, ld));
    }
    plain
        .map(|ld| (BlasOp::N, ld))
        .or(transposed.map(|ld| (BlasOp::T, ld)))
}

/// cuBLAS requires the strides of a strided-batched GEMM to be non-zero, so
/// members cannot share an operand by a stride of 0.
pub(super) fn admit_member_strides(strides: [usize; 3], members: usize) -> Result<(), DenseError> {
    if members > 1 && strides.contains(&0) {
        return Err(DenseError::Unsupported {
            op: BATCHED_OP,
            message: "a member stride of 0 is outside the strided-batched GEMM's domain".into(),
        });
    }
    Ok(())
}

fn not_blas(op: &'static str, what: &str) -> DenseError {
    DenseError::Unsupported {
        op,
        message: format!(
            "the {what} region is not a BLAS matrix (unit inner stride, leading dimension at \
             least its row count)"
        ),
    }
}

pub(super) fn narrow(op: &'static str, field: &str, value: usize) -> Result<i32, DenseError> {
    i32::try_from(value).map_err(|_| DenseError::Unsupported {
        op,
        message: format!("{field} = {value} exceeds the i32 range of the cuBLAS entry points"),
    })
}

/// One validated cuBLAS GEMM: sizes narrowed, element offsets and the
/// exclusive element end of each operand's footprint, checked against its
/// buffer before the session opens and again against the allocation inside.
struct GemmCall {
    ops: [BlasOp; 2],
    mnk: [i32; 3],
    ld: [i32; 3],
    offset: [usize; 3],
    end: [usize; 3],
    /// `(stride_a, stride_b, stride_c, count)` for a strided-batched call.
    batch: Option<([i64; 3], i32)>,
}

#[allow(clippy::too_many_arguments)]
fn cuda_gemm_region_strided_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    dst_ld: usize,
    lhs: &CudaDenseStorage,
    lhs_offset: usize,
    lhs_strides: [usize; 2],
    lhs_conj: bool,
    rhs: &CudaDenseStorage,
    rhs_offset: usize,
    rhs_strides: [usize; 2],
    rhs_conj: bool,
    m: usize,
    k: usize,
    n: usize,
    alpha: D,
    beta: D,
) -> Result<(), DenseError> {
    ensure_cuda_device(
        ctx.device,
        OP,
        &[
            ("dst", dst.device),
            ("lhs", lhs.device),
            ("rhs", rhs.device),
        ],
    )?;
    for operand in [&*dst, lhs, rhs] {
        ensure_payload_dtype::<D>(OP, operand)?;
    }
    lhs.check_matrix_bound([m, k], lhs_strides, lhs_offset)?;
    rhs.check_matrix_bound([k, n], rhs_strides, rhs_offset)?;
    dst.check_matrix_bound([m, n], [1, dst_ld], dst_offset)?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == D::ZERO {
        if dst_ld == m || n == 1 {
            return scale_compact::<D>(ctx, OP, dst, dst_offset, m * n, beta);
        }
        let region = CudaRegion::new(vec![m, n], vec![1, dst_ld], dst_offset)?;
        return cuda_region_scale::<D>(ctx, dst, &region, beta);
    }
    let (lhs_op, lda) = blas_operand([m, k], lhs_strides, lhs_conj && D::IS_COMPLEX)
        .ok_or_else(|| not_blas(OP, "lhs"))?;
    let (rhs_op, ldb) = blas_operand([k, n], rhs_strides, rhs_conj && D::IS_COMPLEX)
        .ok_or_else(|| not_blas(OP, "rhs"))?;
    let ldc = match blas_operand([m, n], [1, dst_ld], false) {
        Some((BlasOp::N, ldc)) => ldc,
        _ => return Err(not_blas(OP, "destination")),
    };
    let end = |shape: [usize; 2], strides: [usize; 2], offset: usize| {
        (shape[0] - 1) * strides[0] + (shape[1] - 1) * strides[1] + offset + 1
    };
    let call = GemmCall {
        ops: [lhs_op, rhs_op],
        mnk: [
            narrow(OP, "m", m)?,
            narrow(OP, "n", n)?,
            narrow(OP, "k", k)?,
        ],
        ld: [
            narrow(OP, "lda", lda)?,
            narrow(OP, "ldb", ldb)?,
            narrow(OP, "ldc", ldc)?,
        ],
        offset: [lhs_offset, rhs_offset, dst_offset],
        // `check_matrix_bound` proved each end fits the buffer, so none overflows.
        end: [
            end([m, k], lhs_strides, lhs_offset),
            end([k, n], rhs_strides, rhs_offset),
            end([m, n], [1, dst_ld], dst_offset),
        ],
        batch: None,
    };
    gemm::<D>(ctx, OP, &call, [lhs, rhs, &*dst], alpha, beta)
}
/// `members` independent column-major GEMMs at a fixed member stride per
/// operand, as ONE cuBLAS strided-batched GEMM:
/// `dst[dst_offset + i·dst_member_stride][m x n] = alpha · ops[0](lhs)[lhs_offset
/// + i·lhs_member_stride][m x k] · ops[1](rhs)[rhs_offset +
/// i·rhs_member_stride][k x n] + beta · dst[...]` for `i < members`, `ops` read as
/// [`cuda_gemm_region_with_ops_into`] reads them (`beta = 0` overwrites without
/// reading `dst`; `alpha = 0` or `k = 0` scales the destination by `beta`
/// without reading the operands, through one [`cuda_region_scale`] over every
/// member).
///
/// One submission, and one `gemm_calls` count, whatever `members` is. The
/// destination must be injective (members may not overlap), every region must
/// lie inside its buffer's active length, and every size and stride must fit
/// cuBLAS's integer range; a product over several members refuses a member
/// stride of 0 ([`DenseError::Unsupported`]), which cuBLAS excludes;
/// all are checked before any device work.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cuda_gemm_region_batched_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    dst_member_stride: usize,
    lhs: &CudaDenseStorage,
    lhs_offset: usize,
    lhs_member_stride: usize,
    rhs: &CudaDenseStorage,
    rhs_offset: usize,
    rhs_member_stride: usize,
    m: usize,
    k: usize,
    n: usize,
    ops: [MatrixOp; 2],
    members: usize,
    alpha: D,
    beta: D,
) -> Result<(), DenseError> {
    ensure_cuda_device(
        ctx.device,
        BATCHED_OP,
        &[
            ("dst", dst.device),
            ("lhs", lhs.device),
            ("rhs", rhs.device),
        ],
    )?;
    for operand in [&*dst, lhs, rhs] {
        ensure_payload_dtype::<D>(BATCHED_OP, operand)?;
    }
    let dst_region = CudaRegion::new(
        vec![m, n, members],
        vec![1, m, dst_member_stride],
        dst_offset,
    )?;
    let (lhs_strides, lhs_conj) = cuda_operand_view(ops[0], m, k);
    let (rhs_strides, rhs_conj) = cuda_operand_view(ops[1], k, n);
    let operand = |[rows, cols]: [usize; 2], [row, col]: [usize; 2], member, offset| {
        CudaRegion::new(vec![rows, cols, members], vec![row, col, member], offset)
    };
    let lhs_region = operand([m, k], lhs_strides, lhs_member_stride, lhs_offset)?;
    let rhs_region = operand([k, n], rhs_strides, rhs_member_stride, rhs_offset)?;
    if dst_region.is_empty() {
        return Ok(());
    }
    validate_destination_layout(BATCHED_OP, &dst_region)?;
    validate_region(&dst_region, dst.len)?;
    for (region, len) in [(&lhs_region, lhs.len), (&rhs_region, rhs.len)] {
        if !region.is_empty() {
            validate_region(region, len)?;
        }
    }
    if k == 0 || alpha == D::ZERO {
        // Why not `scale_compact` when the members happen to be contiguous:
        // that holds at one member and not at several, so the submission
        // structure of a member replay would depend on its member count.
        // The region scale is one submission over every member at any count,
        // and the engine keeps the templates it reads.
        return cuda_region_scale::<D>(ctx, dst, &dst_region, beta);
    }
    admit_member_strides(
        [lhs_member_stride, rhs_member_stride, dst_member_stride],
        members,
    )?;
    let (lhs_op, lda) = blas_operand([m, k], lhs_strides, lhs_conj && D::IS_COMPLEX)
        .ok_or_else(|| not_blas(BATCHED_OP, "lhs"))?;
    let (rhs_op, ldb) = blas_operand([k, n], rhs_strides, rhs_conj && D::IS_COMPLEX)
        .ok_or_else(|| not_blas(BATCHED_OP, "rhs"))?;
    let stride =
        |value: usize| i64::try_from(value).map_err(|_| DenseError::StrideOverflow { value });
    let call = GemmCall {
        ops: [lhs_op, rhs_op],
        mnk: [
            narrow(BATCHED_OP, "m", m)?,
            narrow(BATCHED_OP, "n", n)?,
            narrow(BATCHED_OP, "k", k)?,
        ],
        ld: [
            narrow(BATCHED_OP, "lda", lda)?,
            narrow(BATCHED_OP, "ldb", ldb)?,
            narrow(BATCHED_OP, "ldc", m)?,
        ],
        offset: [lhs_offset, rhs_offset, dst_offset],
        end: [
            lhs_region.last_position()? + 1,
            rhs_region.last_position()? + 1,
            dst_region.last_position()? + 1,
        ],
        batch: Some((
            [
                stride(lhs_member_stride)?,
                stride(rhs_member_stride)?,
                stride(dst_member_stride)?,
            ],
            narrow(BATCHED_OP, "batch count", members)?,
        )),
    };
    gemm::<D>(ctx, BATCHED_OP, &call, [lhs, rhs, &*dst], alpha, beta)
}

/// `dst[offset..offset + len] = beta · dst[...]` in place on the engine's
/// stream, the destination rule of a GEMM that forms no product (`alpha = 0`
/// or `k = 0`): nothing at `beta = 1`, a byte-zero fill at `beta = 0` (either
/// sign; `+0` in every dtype, the destination not read, as the Host fills),
/// and one `cublas<t>scal` otherwise. Neither uploads a template or allocates,
/// so a warm call transfers nothing whatever `beta` is. The range was
/// bounds-checked by the caller; it is checked again against the allocation.
/// Counts one `copy_calls` for the fill and one `elementwise_calls` for the
/// scale.
fn scale_compact<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    op: &'static str,
    dst: &CudaDenseStorage,
    offset: usize,
    len: usize,
    beta: D,
) -> Result<(), DenseError> {
    if beta == D::ONE || len == 0 {
        return Ok(());
    }
    let zero = beta == D::ZERO;
    let count = narrow(op, "scaled element count", len)?;
    in_session(ctx, op, |session| {
        let typed =
            D::typed(&dst.tensor).ok_or_else(|| runtime_error(op, "payload dtype".into()))?;
        let tensor = session.tensor_mut(typed)?;
        let size = std::mem::size_of::<D>();
        let inside = offset
            .checked_add(len)
            .and_then(|end| end.checked_mul(size))
            .is_some_and(|end| end <= tensor.byte_len());
        if !inside {
            return Err(runtime_error(
                op,
                "a scaled destination exceeds its allocation".into(),
            ));
        }
        let address = tensor.raw_ptr() as u64 + (offset * size) as u64;
        let stream = session.stream().raw_handle();
        if zero {
            return fill_zero(address, len * size, stream, op);
        }
        let mut handle = session.resource(|| CublasHandle::create(stream))?;
        handle.bind(stream)?;
        submit_scale::<D>(handle.handle, count, address, beta)
    })?;
    record(|stats| {
        if zero {
            stats.copy_calls += 1;
        } else {
            stats.elementwise_calls += 1;
        }
    });
    Ok(())
}

#[allow(unsafe_code)]
fn fill_zero(address: u64, bytes: usize, stream: u64, op: &'static str) -> TfResult<()> {
    use tenferro_gpu::cuda::cudarc::driver::sys;
    // SAFETY: `address .. address + bytes` lies inside a registered allocation
    // of this runtime (checked against its byte length by the caller), which
    // the caller holds exclusively; the fill is enqueued on the session's own
    // stream, so the allocation outlives it (tenferro frees in stream order).
    // Zero bytes are `+0` in every admitted payload.
    let status =
        unsafe { sys::cuMemsetD8Async(address, 0, bytes, stream as usize as sys::CUstream) };
    if status != sys::CUresult::CUDA_SUCCESS {
        return Err(runtime_error(op, format!("cuMemsetD8Async: {status:?}")));
    }
    Ok(())
}

#[allow(unsafe_code)]
fn submit_scale<D: CudaScalar>(
    handle: cublas::cublasHandle_t,
    count: i32,
    address: u64,
    beta: D,
) -> TfResult<()> {
    let beta = Coefficient(beta);
    macro_rules! scal {
        ($entry:ident, $t:ty) => {
            cublas::$entry(
                handle,
                count,
                (&beta.0 as *const D).cast::<$t>(),
                address as usize as *mut $t,
                1,
            )
        };
    }
    // SAFETY: as in `submit`: the handle is this engine's, bound to the
    // session's stream with its context current; `D` is the destination's
    // payload and layout-identical to the entry's element type; `beta` is a
    // live, aligned host value read in host pointer mode. `count` elements at
    // unit stride from `address` lie inside the destination's allocation
    // (checked in `scale_compact`), which the caller holds exclusively.
    let status = unsafe {
        match D::DTYPE {
            DenseDType::F32 => scal!(cublasSscal_v2, f32),
            DenseDType::F64 => scal!(cublasDscal_v2, f64),
            DenseDType::C32 => scal!(cublasCscal_v2, cublas::cuComplex),
            DenseDType::C64 => scal!(cublasZscal_v2, cublas::cuDoubleComplex),
            _ => cublas::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
        }
    };
    cublas_check("cublas<t>scal", status)
}

/// Submits `call` on the engine's stream with symtn's cuBLAS handle,
/// creating the handle on the engine's first GEMM. `operands` is
/// `[lhs, rhs, dst]`; `dst` is borrowed shared only to read its address, and
/// the caller holds it exclusively.
fn gemm<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    op: &'static str,
    call: &GemmCall,
    operands: [&CudaDenseStorage; 3],
    alpha: D,
    beta: D,
) -> Result<(), DenseError> {
    in_session(ctx, op, |session| {
        let stream = session.stream().raw_handle();
        let mut handle = session.resource(|| CublasHandle::create(stream))?;
        handle.bind(stream)?;
        let mut address = [0u64; 3];
        for (slot, storage) in operands.into_iter().enumerate() {
            let typed = D::typed(&storage.tensor)
                .ok_or_else(|| runtime_error(op, "payload dtype".into()))?;
            let (pointer, bytes) = if slot == 2 {
                let tensor = session.tensor_mut(typed)?;
                (tensor.raw_ptr() as u64, tensor.byte_len())
            } else {
                let tensor = session.tensor(typed)?;
                (tensor.raw_ptr() as u64, tensor.byte_len())
            };
            let size = std::mem::size_of::<D>();
            let inside = call.end[slot]
                .checked_mul(size)
                .is_some_and(|end| end <= bytes);
            if !inside {
                return Err(runtime_error(
                    op,
                    "a GEMM operand's footprint exceeds its allocation".into(),
                ));
            }
            address[slot] = pointer + (call.offset[slot] * size) as u64;
        }
        submit::<D>(handle.handle, call, address, alpha, beta)
    })?;
    record(|stats| stats.gemm_calls += 1);
    Ok(())
}

/// symtn's cuBLAS handle for one engine, in tenferro's vendor-resource
/// store: host pointer mode, default math mode (no TF32 for `f32`; cuBLAS
/// enables reduced-precision paths only on request), bound to the engine's
/// stream. Created by the engine's first cuBLAS call or
/// [`CudaDenseContext::warm_up`]; destroyed when the engine clears its vendor
/// resources or is dropped.
pub(super) struct CublasHandle {
    context: RetainedContext,
    pub(super) handle: cublas::cublasHandle_t,
    stream: u64,
}

// SAFETY: `Session::resource` requires `Send + Sync`. The handle is used only
// inside `with_raw`, where the engine is borrowed exclusively (so no two
// threads use it at once) and its context is current; `Drop` makes the
// context current itself. The primary-context retain taken at creation keeps
// the handle's context alive until `Drop`.
#[allow(unsafe_code)]
unsafe impl Send for CublasHandle {}
#[allow(unsafe_code)]
unsafe impl Sync for CublasHandle {}

impl Drop for CublasHandle {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let handle = self.handle;
        self.context.release(|| {
            // SAFETY: `handle` was created in the retained context, which
            // `release` has made current and synchronized, so no call of it is
            // in flight; it is destroyed once. The engine's stream it is bound
            // to may already be destroyed (the engine drops its runtime handle
            // before this store), so the handle is re-bound to the legacy
            // null stream first and destruction never touches the stale one.
            // Residual: `cublasSetStream_v2` itself only records the new
            // stream (and resets the handle's workspace to its default pool);
            // it does not use the old stream, so the re-bind is safe whether
            // or not the old stream still exists.
            unsafe {
                let _ = cublas::cublasSetStream_v2(handle, std::ptr::null_mut());
                let _ = cublas::cublasDestroy_v2(handle);
            }
        });
    }
}

pub(super) fn cublas_check(op: &str, status: cublas::cublasStatus_t) -> TfResult<()> {
    if status == cublas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    Err(runtime_error("cuda_cublas", format!("{op}: {status:?}")))
}

impl CublasHandle {
    /// Creates and configures the handle in the current context. Runs inside
    /// the raw scope.
    #[allow(unsafe_code)]
    pub(super) fn create(stream: u64) -> TfResult<Self> {
        // A missing library answers the first symbol resolution with a panic,
        // so it is probed first and refused as a typed error.
        // SAFETY: the probe opens the library and binds nothing.
        if !unsafe { cublas::is_culib_present() } {
            return Err(runtime_error(
                "cuda_cublas",
                "cuBLAS is not loadable: no libcublas candidate dlopens".into(),
            ));
        }
        let context = RetainedContext::retain_current("cuda_cublas")?;
        let mut raw = MaybeUninit::<cublas::cublasHandle_t>::uninit();
        // SAFETY: writes one handle through a valid pointer; the retained
        // context is current, so the handle is created in it.
        let status = unsafe { cublas::cublasCreate_v2(raw.as_mut_ptr()) };
        if let Err(error) = cublas_check("cublasCreate_v2", status) {
            context.release(|| {});
            return Err(error);
        }
        let mut handle = Self {
            context,
            // SAFETY: `cublasCreate_v2` succeeded, so it wrote the handle.
            handle: unsafe { raw.assume_init() },
            stream: 0,
        };
        // From here `Drop` destroys the handle on any error.
        // SAFETY: `handle.handle` is the live handle created above.
        unsafe {
            cublas_check(
                "cublasSetPointerMode_v2",
                cublas::cublasSetPointerMode_v2(
                    handle.handle,
                    cublas::cublasPointerMode_t::CUBLAS_POINTER_MODE_HOST,
                ),
            )?;
            cublas_check(
                "cublasSetMathMode",
                cublas::cublasSetMathMode(handle.handle, cublas::cublasMath_t::CUBLAS_DEFAULT_MATH),
            )?;
        }
        handle.bind(stream)?;
        Ok(handle)
    }

    /// Binds the handle to the session's stream, if it is not already.
    #[allow(unsafe_code)]
    pub(super) fn bind(&mut self, stream: u64) -> TfResult<()> {
        if self.stream == stream {
            return Ok(());
        }
        // SAFETY: the handle is live and its context current (raw scope);
        // `stream` is the session's own stream, valid for the session.
        let status = unsafe {
            cublas::cublasSetStream_v2(self.handle, stream as usize as cublas::cudaStream_t)
        };
        cublas_check("cublasSetStream_v2", status)?;
        self.stream = stream;
        Ok(())
    }
}

/// A coefficient with CUDA's 16-byte `double2` alignment, which `num_complex`
/// (8) does not promise; over-aligned for the narrower payloads.
#[repr(C, align(16))]
struct Coefficient<D>(D);

fn operation(op: BlasOp) -> cublas::cublasOperation_t {
    match op {
        BlasOp::N => cublas::cublasOperation_t::CUBLAS_OP_N,
        BlasOp::T => cublas::cublasOperation_t::CUBLAS_OP_T,
        BlasOp::C => cublas::cublasOperation_t::CUBLAS_OP_C,
    }
}

#[allow(unsafe_code)]
fn submit<D: CudaScalar>(
    handle: cublas::cublasHandle_t,
    call: &GemmCall,
    [a, b, c]: [u64; 3],
    alpha: D,
    beta: D,
) -> TfResult<()> {
    let alpha = Coefficient(alpha);
    let beta = Coefficient(beta);
    let [transa, transb] = call.ops.map(operation);
    let [m, n, k] = call.mnk;
    let [lda, ldb, ldc] = call.ld;
    macro_rules! dispatch {
        ($single:ident, $batched:ident, $t:ty) => {{
            let alpha = (&alpha.0 as *const D).cast::<$t>();
            let beta = (&beta.0 as *const D).cast::<$t>();
            let (a, b, c) = (
                a as usize as *const $t,
                b as usize as *const $t,
                c as usize as *mut $t,
            );
            match call.batch {
                None => cublas::$single(
                    handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
                ),
                Some(([stride_a, stride_b, stride_c], count)) => cublas::$batched(
                    handle, transa, transb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b,
                    beta, c, ldc, stride_c, count,
                ),
            }
        }};
    }
    // SAFETY: `handle` is this engine's live handle, bound to the session's
    // stream, with its context current (raw scope). `D` is the payload of
    // every operand (`ensure_payload_dtype`) and is layout-identical to the
    // entry's element type selected by `D::DTYPE` (`f32`, `f64`, and the
    // `repr(C)` `{re, im}` pairs `cuComplex`/`cuDoubleComplex`); `alpha` and
    // `beta` are live, 16-byte-aligned host values, read in host pointer mode
    // before the call returns. Each address is a registered allocation of
    // this runtime (`Session::tensor`/`tensor_mut`) plus the operand's offset,
    // and the operand's footprint under `(op, ld, m, n, k)` — and, batched,
    // every member's at its stride — ends at `call.end`, proven inside both
    // the buffer's active length (before the session) and its allocation
    // (in `gemm`). cuBLAS writes only the destination footprint, which the
    // caller holds exclusively: its columns are disjoint (`ldc ≥ m`), and
    // batched members are proven injective. With `beta = 0` cuBLAS does not
    // read `c`. The work is enqueued on the session's stream, and tenferro
    // frees buffers in that stream's order, so every operand outlives it.
    let status = unsafe {
        match D::DTYPE {
            DenseDType::F32 => dispatch!(cublasSgemm_v2, cublasSgemmStridedBatched, f32),
            DenseDType::F64 => dispatch!(cublasDgemm_v2, cublasDgemmStridedBatched, f64),
            DenseDType::C32 => {
                dispatch!(cublasCgemm_v2, cublasCgemmStridedBatched, cublas::cuComplex)
            }
            DenseDType::C64 => {
                dispatch!(
                    cublasZgemm_v2,
                    cublasZgemmStridedBatched,
                    cublas::cuDoubleComplex
                )
            }
            _ => cublas::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
        }
    };
    cublas_check(
        if call.batch.is_some() {
            "cublas<t>gemmStridedBatched"
        } else {
            "cublas<t>gemm"
        },
        status,
    )
}
