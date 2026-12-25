//! What symtn's own device resources share: the raw session they run in
//! and the primary-context retain that keeps a resource's driver handles
//! valid until the resource is dropped.
//!
//! The vendor-resource store (`Session::resource`) is the engine's, so a
//! resource lives exactly as long as the engine (or until
//! `clear_vendor_resources`). The engine's own fields may already be
//! released when the store drops it — its runtime handle is declared before
//! the store — so a resource never relies on the engine's context: it retains
//! the device's primary context itself and releases it last.

use tenferro_gpu::cuda::cudarc::driver::{result as driver, sys};
use tenferro_gpu::cuda::raw::Session;

use super::*;

pub(super) type TfResult<T> = Result<T, tenferro_tensor::Error>;

pub(super) fn runtime_error(op: &'static str, message: String) -> tenferro_tensor::Error {
    tenferro_tensor::Error::runtime_state(op, message)
}

/// Runs `f` inside the raw session of the context's CUDA engine.
///
/// The session holds the runtime's one submission lock from start to end, and
/// that lock is not reentrant. So `f` must work through the session alone: a
/// call on a [`CudaRuntime`], such as `PinnedHostBuffer::new`, an upload, a
/// download or `synchronize`, waits for its own thread forever. Whatever needs
/// the runtime is made before the session, by a function that takes the
/// context: it cannot be called from `f`, which has borrowed it.
pub(super) fn in_session<R>(
    ctx: &mut CudaDenseContext,
    op: &'static str,
    f: impl FnOnce(&mut Session<'_>) -> TfResult<R>,
) -> Result<R, DenseError> {
    with_cuda_engine(&mut *ctx.backend, |engine| engine.with_raw(op, f))
        .ok_or_else(|| DenseError::Unsupported {
            op,
            message: "symtn's device resources need the caller's CUDA engine".to_string(),
        })?
        .map_err(|error| cuda_error(op, error))
}

/// The installed driver's CUDA version (`cuDriverGetVersion`; 12040 for
/// 12.4). Needs no current context.
#[allow(unsafe_code)]
pub(super) fn driver_version(op: &'static str) -> TfResult<i32> {
    let mut version = 0;
    // SAFETY: writes one `c_int` through a valid pointer.
    let status = unsafe { sys::cuDriverGetVersion(&mut version) };
    if status != sys::CUresult::CUDA_SUCCESS {
        return Err(runtime_error(op, format!("cuDriverGetVersion: {status:?}")));
    }
    Ok(version)
}

/// The current context's device. Runs inside the raw scope, where t4a has
/// made the runtime's context current.
#[allow(unsafe_code)]
pub(super) fn current_device(op: &'static str) -> TfResult<sys::CUdevice> {
    let mut device: sys::CUdevice = 0;
    // SAFETY: writes one `CUdevice` through a valid pointer; a context is current.
    let status = unsafe { sys::cuCtxGetDevice(&mut device) };
    if status != sys::CUresult::CUDA_SUCCESS {
        return Err(runtime_error(op, format!("cuCtxGetDevice: {status:?}")));
    }
    Ok(device)
}

/// A retain of the primary context that was current when the resource was
/// created, released when the resource drops.
pub(super) struct RetainedContext {
    pub(super) context: sys::CUcontext,
    pub(super) device: sys::CUdevice,
}

impl RetainedContext {
    /// Retains the current context's device's primary context. Runs inside
    /// the raw scope, where t4a has made the runtime's context current; any
    /// other current context is refused.
    #[allow(unsafe_code)]
    pub(super) fn retain_current(op: &'static str) -> TfResult<Self> {
        let current = driver::ctx::get_current()
            .map_err(|error| runtime_error(op, format!("cuCtxGetCurrent: {error}")))?
            .ok_or_else(|| runtime_error(op, "no current context inside the raw scope".into()))?;
        let device = current_device(op)?;
        // SAFETY: `device` is the current context's device. The retain is
        // released by `release`, which the owner calls once from its `Drop`.
        let context = unsafe { driver::primary_ctx::retain(device) }
            .map_err(|error| runtime_error(op, format!("cuDevicePrimaryCtxRetain: {error}")))?;
        let retained = Self { context, device };
        if context != current {
            retained.release(|| {});
            return Err(runtime_error(
                op,
                "the raw scope's context is not the device's primary context".into(),
            ));
        }
        Ok(retained)
    }

    /// Makes the retained context current, synchronizes it, runs `teardown`
    /// (the owner's handle release), releases the retain and restores the
    /// previous binding, as t4a's `ContextHolder::drop` does. Work of the
    /// resource may still be in flight on the engine's stream (submissions
    /// are asynchronous and `clear_vendor_resources` does not synchronize),
    /// so the synchronize comes before `teardown`: nothing of the resource
    /// runs when it is released.
    #[allow(unsafe_code)]
    pub(super) fn release(&self, teardown: impl FnOnce()) {
        // SAFETY: `context` is the primary context this value retained (and
        // releases here, once — `release` is called only from the owner's
        // `Drop`, or on the error path before the owner exists), so it is live.
        unsafe {
            let previous = driver::ctx::get_current().ok().flatten();
            let _ = driver::ctx::set_current(self.context);
            let _ = driver::ctx::synchronize();
            teardown();
            let _ = driver::primary_ctx::release(self.device);
            match previous {
                Some(previous) if previous == self.context => {}
                Some(previous) => {
                    let _ = driver::ctx::set_current(previous);
                }
                None => {
                    let _ = driver::ctx::set_current(std::ptr::null_mut());
                }
            }
        }
    }
}
