//! symtn's small-factor kernels on the caller's CUDA engine: every block of
//! one factorization call that fits one CTA's shared memory, solved in one
//! launch on tenferro's own stream through the public raw session, its
//! factors written straight into the caller's output regions.
//!
//! Why a symtn kernel and not cuSOLVER: on small blocks the device cost is
//! per block, not per flop (about ten submissions per QR block, and a
//! status barrier per SVD and EIGH block inside tenferro), and cuSOLVER's
//! batched routines take equal shapes only (SVD and EIGH up to 32×32), which
//! tenferro does not expose. One CTA per block keeps each block's own shape,
//! so nothing is padded. The kernel runs the reference algorithm (LAPACK
//! `geqr2`/`ung2r` for QR) and the Host gauge. Its only `unsafe` is the
//! launch call, documented with the invariant that makes it sound.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;
use crate::cost::{CudaSmallFactorCosts, CudaSmallFactorDevice};
use crate::cuda_small_factor_table::{
    CudaSmallFactorBounds, CudaSmallFactorOp, CudaSmallFactorTableHost,
};

const OP: &str = "cuda_small_qr";

/// The small QR kernel's source; its entries are indexed by
/// [`CudaScalar::OPERAND_SLOT`].
pub(super) struct SmallQrKernel;

impl KernelSource for SmallQrKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_small_qr.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("small_qr.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_small_qr_f32",
        "symtn_small_qr_f64",
        "symtn_small_qr_c32",
        "symtn_small_qr_c64",
    ];
    const DYNAMIC_SHARED: bool = true;
}

fn runtime_error(message: String) -> tenferro_tensor::Error {
    raw_session::runtime_error(OP, message)
}

/// What the small-factor split reads from the context's device
/// ([`CudaSmallFactorDevice`]): the dynamic shared memory one CTA may opt in
/// to (`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`; a block fits the kernel when its
/// footprint, [`CudaSmallFactorOp::footprint`], is at most this), the SM
/// count and the shared memory per SM. Device attribute reads: they neither
/// compile nor load the kernel, so a call that routes no block to the kernel
/// never does (its first launch or [`CudaDenseContext::warm_up`] loads it).
/// No transfer.
///
/// Why the device's limit and not the loaded entries' opt-in: the kernel
/// takes no static shared memory, so the two are equal (the launch refuses
/// a table above the entries' opt-in).
pub fn cuda_small_factor_device(
    ctx: &mut CudaDenseContext,
) -> Result<CudaSmallFactorDevice, DenseError> {
    use tenferro_gpu::cuda::cudarc::driver::sys::CUdevice_attribute as Attribute;
    in_session(ctx, OP, |_| {
        let device = raw_session::current_device(OP)?;
        let read = |attribute| nvrtc_module::device_attribute(OP, device, attribute);
        Ok(CudaSmallFactorDevice {
            shared_limit: nvrtc_module::shared_optin(OP, device)? as usize,
            sms: read(Attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize,
            shared_per_sm: read(
                Attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            )? as usize,
        })
    })
}

/// The split constants for `op` at payload `D` on the context's device: the
/// sm_80 entry, which other device classes use too until measured, or what
/// [`set_cuda_small_factor_costs`] set on the engine.
pub fn cuda_small_factor_costs<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    op: CudaSmallFactorOp,
) -> CudaSmallFactorCosts {
    #[cfg(any(test, feature = "testing"))]
    if let Some(costs) = costs_override(ctx.engine_mut()) {
        return costs;
    }
    #[cfg(not(any(test, feature = "testing")))]
    let _ = &ctx;
    CudaSmallFactorCosts::sm80_for(op, D::OPERAND_SLOT)
}

/// Constants an engine uses in place of the sm_80 entries.
#[cfg(any(test, feature = "testing"))]
struct SmallFactorCostsOverride(CudaSmallFactorCosts);

#[cfg(any(test, feature = "testing"))]
fn costs_override(engine: &mut dyn Engine) -> Option<CudaSmallFactorCosts> {
    let kept = crate::engine_slot::checkout::<SmallFactorCostsOverride>(engine)?;
    let costs = kept.0;
    crate::engine_slot::checkin(engine, kept, |_| 0);
    Some(costs)
}

/// Makes `engine`'s device factorizations split their blocks with `costs`
/// from now on (`None`: the device's own constants), so a test or a
/// measurement can force every fitting block into the kernel
/// ([`CudaSmallFactorCosts::ALL_KERNEL`]), every block onto the per-block
/// path ([`CudaSmallFactorCosts::ALL_PER_BLOCK`]), or a chosen split. The
/// override lives in the engine's extension store, so clearing that store
/// removes it.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn set_cuda_small_factor_costs(engine: &mut dyn Engine, costs: Option<CudaSmallFactorCosts>) {
    let _ = crate::engine_slot::checkout::<SmallFactorCostsOverride>(engine);
    if let Some(costs) = costs {
        crate::engine_slot::checkin(engine, SmallFactorCostsOverride(costs), |_| 0);
    }
}

/// A [`CudaSmallFactorTableHost`] uploaded to one engine: an `I64` device
/// tensor and the host summary its launch checks operands against.
pub struct CudaSmallFactorTable {
    tensor: Tensor,
    op: CudaSmallFactorOp,
    jobs: u32,
    shared_bytes: u32,
    bounds: CudaSmallFactorBounds,
}

impl CudaSmallFactorTable {
    /// Uploads `host` (one transfer and one device allocation, counted in
    /// [`cuda_transfer_stats`]); `None` for a table with no job.
    pub fn upload(
        ctx: &CudaDenseContext,
        host: &CudaSmallFactorTableHost,
    ) -> Result<Option<Self>, DenseError> {
        if host.jobs() == 0 {
            return Ok(None);
        }
        // One CTA per job: the grid's x-dimension is at most 2^31 - 1.
        let jobs = i32::try_from(host.jobs())
            .ok()
            .and_then(|jobs| u32::try_from(jobs).ok())
            .ok_or_else(|| cuda_error(OP, "more than 2^31 - 1 small-factor jobs"))?;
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
            op: host.op(),
            jobs,
            shared_bytes: host.shared_bytes(),
            bounds: host.bounds(),
        }))
    }
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `small_qr.cu` (five addresses as `u64`).
#[repr(C)]
#[derive(Clone, Copy)]
struct SmallFactorArgs {
    src: u64,
    left: u64,
    right: u64,
    middle: u64,
    table: u64,
}

/// Every job of `table` (a [`CudaSmallFactorOp::Qr`] table) in one launch:
/// the compact QR of the `m×n` block at `src_offset` of `source`, `Q`
/// (`m×k`, `ld = m`) written at `left_offset` of `q` and the upper trapezoid
/// of `R` (`k×n`, `ld = k`) at `right_offset` of `r`, in the Host gauge
/// (positive diagonal: column `j` of `Q` and row `j` of `R` scaled by the
/// phase of `R_jj`, nothing when it is zero). Nothing below `R`'s diagonal
/// is written: the caller passes zeroed outputs. `source` must hold finite
/// values, the factorizations' input contract checked before.
///
/// The algorithm is LAPACK `geqr2`/`ung2r` in the payload's lane, so `Q` and
/// `R` are the Host's to rounding for a full-rank block (whose
/// positive-diagonal QR is unique); a block whose largest entry lies outside
/// LAPACK's safe range is scaled by an exact power of two first. A replay is
/// bitwise reproducible.
///
/// Every check runs before the launch, so a rejected call writes nothing:
/// the operands' dtype and engine, their lengths against the table's bounds,
/// the shared memory against the device's limit, and distinct allocations for
/// `q` and `r`. The table builder proved the destination ranges disjoint.
/// Each launch counts one `small_factor_launches` in [`cuda_transfer_stats`].
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`], [`DenseError::OutOfBounds`] (an operand
/// shorter than the table's bounds), [`DenseError::Unsupported`] for a table
/// of another factorization, and [`DenseError::Backend`] for a foreign
/// buffer, shared factors, or a failed compile, load or launch.
#[allow(unsafe_code)]
pub fn cuda_small_qr_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaSmallFactorTable,
    source: &CudaDenseStorage,
    q: &mut CudaDenseStorage,
    r: &mut CudaDenseStorage,
) -> Result<(), DenseError> {
    if table.op != CudaSmallFactorOp::Qr {
        return Err(DenseError::Unsupported {
            op: OP,
            message: format!("a {:?} table on the QR kernel", table.op),
        });
    }
    for operand in [source, &*q, &*r] {
        ensure_payload_dtype::<D>(OP, operand)?;
        ctx.ensure_owns(OP, std::slice::from_ref(&operand))?;
    }
    let bounds = table.bounds;
    if source.len() < bounds.src || q.len() < bounds.left || r.len() < bounds.right {
        return Err(DenseError::OutOfBounds);
    }
    let capability = capability(ctx);
    let (q, r) = (&*q, &*r);
    let (jobs, shared_bytes, table_tensor) = (table.jobs, table.shared_bytes, &table.tensor);
    fn typed<D: CudaScalar>(storage: &CudaDenseStorage) -> TfResult<&TypedTensor<D>> {
        D::typed(&storage.tensor).ok_or_else(|| runtime_error("payload dtype".into()))
    }
    in_session(ctx, OP, |session| {
        let module = session.resource(|| KernelModule::<SmallQrKernel>::load(capability))?;
        if shared_bytes > module.shared_limit() {
            return Err(runtime_error(format!(
                "{shared_bytes} bytes of shared memory per block, the device allows {}",
                module.shared_limit()
            )));
        }
        let table_typed = table_tensor
            .as_typed::<i64>()
            .ok_or_else(|| runtime_error("the small-factor table is not i64".into()))?;
        let mut args = SmallFactorArgs {
            src: session.tensor(typed::<D>(source)?)?.raw_ptr() as u64,
            left: session.tensor_mut(typed::<D>(q)?)?.raw_ptr() as u64,
            right: session.tensor_mut(typed::<D>(r)?)?.raw_ptr() as u64,
            middle: 0,
            table: session.tensor(table_typed)?.raw_ptr() as u64,
        };
        if args.left == args.right || args.src == args.left || args.src == args.right {
            return Err(runtime_error("the factors share an allocation".into()));
        }
        let mut params = [(&mut args as *mut SmallFactorArgs).cast::<c_void>()];
        // SAFETY: the function is entry `D::OPERAND_SLOT` of this engine's
        // small QR module (the resource store is per engine, and the raw
        // scope makes its context current), opted in to `shared_limit` bytes
        // of dynamic shared memory, which `shared_bytes` does not exceed;
        // `params` holds one pointer to a `SmallFactorArgs`, the layout of
        // that entry's `Args<T>`, alive for this call. Every address is a
        // registered allocation of this runtime (`Session::tensor`/
        // `tensor_mut`), and the three operands are distinct allocations;
        // `middle` is null and the QR kernel never touches it. CTA `c` reads
        // the table within its words, then only job `order[c]`: its source
        // range (read) and its `Q` and `R` ranges (write), all within the
        // table's bounds, checked above against the operand lengths. The
        // order section is a permutation of the jobs and the builder proved
        // the destination ranges of distinct jobs disjoint, so distinct CTAs
        // write disjoint elements; within a CTA every global element is one
        // thread's, written after the barrier that ends every shared-memory
        // read it depends on. Each CTA's shared working set is its job's
        // footprint, at most `shared_bytes`. The stream is the session's
        // own, so every operand outlives the work (tenferro frees in stream
        // order).
        unsafe {
            nvrtc_module::launch(
                OP,
                module.function(D::OPERAND_SLOT),
                (jobs, 1, 1),
                shared_bytes,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    })?;
    record(|stats| stats.small_factor_launches += 1);
    Ok(())
}

#[cfg(test)]
mod tests;
