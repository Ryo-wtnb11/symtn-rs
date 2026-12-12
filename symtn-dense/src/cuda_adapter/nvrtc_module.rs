//! symtn's own NVRTC kernels on the caller's CUDA engine: the compile (once
//! per process, kernel source and architecture), the module load (once per
//! engine and kernel, in tenferro's engine-owned vendor-resource store), and
//! the launch on tenferro's own stream through the public raw session.
//!
//! `unsafe` code here is confined to the module load (`KernelModule::load`),
//! the unload (`KernelModule`'s `Drop`, inside the shared context release of
//! `raw_session`), the `Send`/`Sync` impls of the module handle, and
//! [`launch`], whose obligations each kernel's call site discharges. cudarc
//! is reached only through tenferro's re-export
//! (`tenferro_gpu::cuda::cudarc`), so it is always the version tenferro
//! itself links.

use std::ffi::{c_void, CString};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use tenferro_gpu::cuda::cudarc::driver::{result as driver, sys};
use tenferro_gpu::cuda::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use tenferro_gpu::cuda::CudaComputeCapability;

use super::raw_session::{self, in_session, RetainedContext, TfResult};
use super::*;

/// One NVRTC kernel source and its entries. The type also names the
/// module's slot in the engine's vendor-resource store, which is keyed by
/// type.
pub(super) trait KernelSource: 'static {
    /// The operation name errors carry.
    const OP: &'static str;
    /// The source's file name, for NVRTC diagnostics and the PTX cache key.
    const FILE: &'static str;
    const SOURCE: &'static str;
    /// The entries [`KernelModule::function`] indexes.
    const ENTRIES: &'static [&'static str];
    /// Whether the entries take dynamic shared memory beyond the default
    /// 48 KiB: the load then opts every entry in up to the device's limit
    /// ([`KernelModule::shared_limit`]).
    const DYNAMIC_SHARED: bool = false;
}

fn runtime_error<K: KernelSource>(message: String) -> tenferro_tensor::Error {
    raw_session::runtime_error(K::OP, message)
}

/// A kernel's PTX per architecture, compiled once per process.
///
/// Why not tenferro's persistent artifact cache: tenferro-gpu 0.13 compiles
/// through it only for its own kernel catalogue (`KernelModules` takes catalogue
/// entries, and the runtime's compile call is crate-private), so a foreign
/// source cannot reach it through the public raw window. A process pays one
/// NVRTC compile per kernel and architecture; the driver's own JIT cache
/// persists the PTX → SASS step across processes.
// ponytail: one entry per kernel source and device architecture this process
// launches on, scanned linearly; bounded by symtn's kernels times the
// distinct GPUs in one machine.
fn ptx<K: KernelSource>(capability: CudaComputeCapability) -> TfResult<Arc<CString>> {
    type Images = Vec<((&'static str, u32, u32), Arc<CString>)>;
    static CACHE: Mutex<Images> = Mutex::new(Vec::new());
    let key = (K::FILE, capability.major, capability.minor);
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, image)) = cache.iter().find(|(known, _)| *known == key) {
        return Ok(Arc::clone(image));
    }
    // PTX targets the virtual architecture; the driver JIT-compiles it for
    // the device at module load.
    let arch = format!("compute_{}{}", key.1, key.2);
    let options = CompileOptions {
        fmad: Some(false),
        ftz: Some(false),
        prec_div: Some(true),
        prec_sqrt: Some(true),
        options: vec![format!("--gpu-architecture={arch}"), "-std=c++17".into()],
        name: Some(K::FILE.into()),
        ..Default::default()
    };
    let source = compile_ptx_with_opts(K::SOURCE, options)
        .map_err(|error| runtime_error::<K>(format!("NVRTC: {error}")))?
        .to_src();
    let image =
        Arc::new(CString::new(source).map_err(|error| runtime_error::<K>(error.to_string()))?);
    cache.push((key, Arc::clone(&image)));
    Ok(image)
}

/// A loaded module and its entries, one per engine and kernel in tenferro's
/// vendor-resource store (`Session::resource`): created by the kernel's first
/// launch or [`CudaDenseContext::warm_up`], unloaded when the engine clears
/// its vendor resources or is dropped.
pub(super) struct KernelModule<K> {
    context: RetainedContext,
    module: sys::CUmodule,
    functions: Vec<sys::CUfunction>,
    shared_limit: u32,
    kernel: PhantomData<fn() -> K>,
}

// SAFETY: `Session::resource` requires `Send + Sync`. The fields are plain
// driver handles, used only inside `with_raw`, where the engine is borrowed
// exclusively and its context is current; `Drop` makes the context current
// itself. The primary-context retain taken at load keeps every handle valid
// until `Drop` releases it.
#[allow(unsafe_code)]
unsafe impl<K> Send for KernelModule<K> {}
#[allow(unsafe_code)]
unsafe impl<K> Sync for KernelModule<K> {}

impl<K> Drop for KernelModule<K> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let module = self.module;
        self.context.release(|| {
            if !module.is_null() {
                // SAFETY: `module` was loaded into the retained context, which
                // `release` has made current and synchronized, and is
                // unloaded once.
                let _ = unsafe { driver::module::unload(module) };
            }
        });
    }
}

impl<K: KernelSource> KernelModule<K> {
    /// Loads the module into the current context. Runs inside the raw scope,
    /// where t4a has made the runtime's context current.
    #[allow(unsafe_code)]
    pub(super) fn load(capability: CudaComputeCapability) -> TfResult<Self> {
        let image = ptx::<K>(capability)?;
        let mut module = Self {
            context: RetainedContext::retain_current(K::OP)?,
            module: std::ptr::null_mut(),
            functions: Vec::with_capacity(K::ENTRIES.len()),
            shared_limit: 0,
            kernel: PhantomData,
        };
        // SAFETY: `image` is a NUL-terminated PTX string; the context is current.
        module.module = unsafe { driver::module::load_data(image.as_ptr().cast()) }
            .map_err(|error| runtime_error::<K>(format!("cuModuleLoadData: {error}")))?;
        for name in K::ENTRIES {
            let name =
                CString::new(*name).map_err(|error| runtime_error::<K>(error.to_string()))?;
            // SAFETY: `module.module` is the live module loaded just above.
            let function = unsafe { driver::module::get_function(module.module, name) }
                .map_err(|error| runtime_error::<K>(format!("cuModuleGetFunction: {error}")))?;
            module.functions.push(function);
        }
        if K::DYNAMIC_SHARED {
            module.shared_limit = module.opt_in_shared()?;
        }
        Ok(module)
    }

    /// Opts every entry in to the most dynamic shared memory one block may
    /// take on this device (`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`, less the
    /// entry's static shared memory) and returns the smallest such limit.
    #[allow(unsafe_code)]
    fn opt_in_shared(&self) -> TfResult<u32> {
        let error =
            |what: &str, error: driver::DriverError| runtime_error::<K>(format!("{what}: {error}"));
        let optin = i32::try_from(shared_optin(K::OP, self.context.device)?).unwrap_or(i32::MAX);
        let mut limit = i32::MAX;
        for &function in &self.functions {
            use sys::CUfunction_attribute_enum as Attribute;
            // SAFETY: `function` is an entry of the live module, in the
            // current context.
            let fixed = unsafe {
                driver::function::get_function_attribute(
                    function,
                    Attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                )
            }
            .map_err(|e| error("cuFuncGetAttribute", e))?;
            let dynamic = optin.saturating_sub(fixed).max(0);
            // SAFETY: as above; the value is within the device's opt-in limit.
            unsafe {
                driver::function::set_function_attribute(
                    function,
                    Attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dynamic,
                )
            }
            .map_err(|e| error("cuFuncSetAttribute", e))?;
            limit = limit.min(dynamic);
        }
        Ok(u32::try_from(limit).unwrap_or(0))
    }

    /// Entry `index` of [`KernelSource::ENTRIES`].
    pub(super) fn function(&self, index: usize) -> sys::CUfunction {
        self.functions[index]
    }

    /// The dynamic shared memory every entry may take per block: what
    /// [`KernelSource::DYNAMIC_SHARED`] opted in to, 0 otherwise.
    pub(super) fn shared_limit(&self) -> u32 {
        self.shared_limit
    }
}

/// `device`'s `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`: the most shared memory,
/// static and dynamic together, one block may opt in to.
pub(super) fn shared_optin(op: &'static str, device: sys::CUdevice) -> TfResult<u32> {
    device_attribute(
        op,
        device,
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    )
}

/// One non-negative integer attribute of `device`.
#[allow(unsafe_code)]
pub(super) fn device_attribute(
    op: &'static str,
    device: sys::CUdevice,
    attribute: sys::CUdevice_attribute,
) -> TfResult<u32> {
    // SAFETY: `device` is a device handle the driver returned (a retained
    // context's, or the current context's).
    let value = unsafe { driver::device::get_attribute(device, attribute) }.map_err(|error| {
        raw_session::runtime_error(op, format!("cuDeviceGetAttribute: {error}"))
    })?;
    Ok(u32::try_from(value).unwrap_or(0))
}

pub(super) fn capability(ctx: &CudaDenseContext) -> CudaComputeCapability {
    ctx.runtime.device_info().compute_capability()
}

/// Compiles (once per process) and loads (once per engine) kernel `K`, so
/// its first launch does not pay it. Idempotent per engine.
pub(super) fn ensure_loaded<K: KernelSource>(ctx: &mut CudaDenseContext) -> Result<(), DenseError> {
    let capability = capability(ctx);
    in_session(ctx, K::OP, |session| {
        session
            .resource(|| KernelModule::<K>::load(capability))
            .map(drop)
    })
}

/// Launches `function` over `grid` blocks of 256 threads on `stream`, each
/// block with `shared_bytes` of dynamic shared memory.
///
/// # Safety
///
/// `function` was loaded into the current context (a [`KernelModule`] of this
/// session's engine); `params` holds one pointer to an argument block whose
/// layout is the entry's parameter, alive for this call; every address in it
/// is a registered allocation of this runtime or null for an operand the
/// kernel never touches; the kernel reads and writes only inside those
/// allocations, and no element is written by two threads; `stream` is the
/// session's own stream, so every operand outlives the work (tenferro frees
/// in stream order); `shared_bytes` is at most what the entry was opted in to
/// ([`KernelModule::shared_limit`], or 48 KiB without the opt-in).
#[allow(unsafe_code)]
pub(super) unsafe fn launch(
    op: &'static str,
    function: sys::CUfunction,
    grid: (u32, u32, u32),
    shared_bytes: u32,
    stream: u64,
    params: &mut [*mut c_void],
) -> TfResult<()> {
    // SAFETY: the caller's obligations above.
    unsafe {
        driver::launch_kernel(
            function,
            grid,
            (256, 1, 1),
            shared_bytes,
            stream as usize as sys::CUstream,
            params,
        )
    }
    .map_err(|error| raw_session::runtime_error(op, format!("cuLaunchKernel: {error}")))
}
