//! The cuSOLVER calls that symtn makes itself, on tenferro's stream through the
//! public raw session: the general eigensolver `cusolverDnXgeev`, which neither
//! tenferro nor tlinalg binds, with the launch of the kernel that finishes its
//! eigenvectors (`eig_vectors.cu`), and the LU of one block.
//!
//! The `unsafe` code of both is here: the engine's solver handle
//! ([`SolverHandle`]), the calls ([`Geev`], [`BlockLu`]) and the launch
//! ([`Columns::launch`]). They take [`Span`]s, elements inside a live
//! allocation of the session.

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use cudarc::cusolver::sys::{
    self as cusolver, cublasOperation_t, cudaDataType, cusolverEigMode_t, cusolverStatus_t,
};
use tenferro_gpu::cuda::raw::Session;
use tenferro_gpu::cuda::{CudaComputeCapability, PinnedHostBuffer};

use super::nvrtc_module::{self, KernelModule, KernelSource};
use super::raw_session::{in_session, runtime_error, RetainedContext, TfResult};
use super::span::Span;
use super::*;

const OP: &str = "cuda_eig";

fn error(message: impl Into<String>) -> tenferro_tensor::Error {
    runtime_error(OP, message.into())
}

fn check(name: &str, status: cusolverStatus_t) -> TfResult<()> {
    match status {
        cusolverStatus_t::CUSOLVER_STATUS_SUCCESS => Ok(()),
        _ => Err(error(format!("{name}: {status:?}"))),
    }
}

/// Refuses a machine without a cuSOLVER that has `Xgeev`, which cuSOLVER has
/// from 11.7.1 (CUDA 12.6).
pub(super) fn require_geev() -> Result<(), DenseError> {
    static FOUND: OnceLock<Result<(), String>> = OnceLock::new();
    let symbols = ["cusolverDnXgeev", "cusolverDnXgeev_bufferSize"];
    let found = FOUND.get_or_init(|| find(&symbols)).clone();
    found.map_err(|reason| DenseError::Unsupported {
        op: OP,
        message: format!("the CUDA general eigensolver needs cusolverDnXgeev: {reason}"),
    })
}

/// Whether the machine has a cuSOLVER with all of `symbols`, or what is
/// missing.
#[allow(unsafe_code)]
fn find(symbols: &[&str]) -> Result<(), String> {
    // cudarc panics on a missing library or symbol, so both are looked up
    // first.
    // SAFETY: opens the library and binds nothing.
    if !unsafe { cusolver::is_culib_present() } {
        return Err("no libcusolver can be loaded".to_string());
    }
    for symbol in symbols {
        // SAFETY: the symbol is only looked up, never called through this
        // type.
        let found = unsafe {
            cusolver::culib()
                .get::<unsafe extern "C" fn()>(symbol.as_bytes())
                .is_ok()
        };
        if !found {
            return Err(format!("the installed cuSOLVER has no {symbol}"));
        }
    }
    Ok(())
}

/// One cuSOLVER handle with its parameters per engine, in tenferro's
/// vendor-resource store.
struct SolverHandle {
    context: RetainedContext,
    handle: cusolver::cusolverDnHandle_t,
    params: cusolver::cusolverDnParams_t,
    stream: u64,
}

// SAFETY: `Session::resource` requires `Send + Sync`. The handles are used only
// inside `with_raw`, where the engine is borrowed exclusively and its context
// is current; `Drop` makes the context current itself. The primary-context
// retain taken at creation keeps that context alive until `Drop`.
#[allow(unsafe_code)]
unsafe impl Send for SolverHandle {}
#[allow(unsafe_code)]
unsafe impl Sync for SolverHandle {}

impl Drop for SolverHandle {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let (handle, params) = (self.handle, self.params);
        self.context.release(|| {
            // SAFETY: both, unless null, were created in the retained context,
            // which `release` has made current and synchronized, so no call of
            // them is in flight, and each is destroyed once. The engine's
            // stream may already be destroyed, so the handle is bound to the
            // null stream first.
            unsafe {
                if !params.is_null() {
                    let _ = cusolver::cusolverDnDestroyParams(params);
                }
                if !handle.is_null() {
                    let _ = cusolver::cusolverDnSetStream(handle, std::ptr::null_mut());
                    let _ = cusolver::cusolverDnDestroy(handle);
                }
            }
        });
    }
}

impl SolverHandle {
    /// Runs inside the raw scope, after [`require_geev`] or [`require_lu`].
    #[allow(unsafe_code)]
    fn create() -> TfResult<Self> {
        let mut own = Self {
            context: RetainedContext::retain_current(OP)?,
            handle: std::ptr::null_mut(),
            params: std::ptr::null_mut(),
            stream: 0,
        };
        // From here `Drop` destroys what exists on any error.
        // SAFETY: each call writes one handle through a valid pointer, in the
        // retained context, which is current.
        unsafe {
            check(
                "cusolverDnCreate",
                cusolver::cusolverDnCreate(&mut own.handle),
            )?;
            check(
                "cusolverDnCreateParams",
                cusolver::cusolverDnCreateParams(&mut own.params),
            )?;
        }
        Ok(own)
    }

    /// Binds the handle to the session's stream, if it is not already.
    #[allow(unsafe_code)]
    fn bind(&mut self, stream: u64) -> TfResult<()> {
        if self.stream == stream {
            return Ok(());
        }
        // SAFETY: the handle is live and its context current (raw scope);
        // `stream` is the session's own stream, valid for the session.
        let status = unsafe {
            cusolver::cusolverDnSetStream(self.handle, stream as usize as cusolver::cudaStream_t)
        };
        check("cusolverDnSetStream", status)?;
        self.stream = stream;
        Ok(())
    }
}

/// Held over each `Xgeev` call and its completion: before cuSOLVER of CUDA
/// 13.0 Update 1 the calls of two host threads race, with one handle or two.
/// The release note of that fix names only `cusolverDnXgeev`, so [`BlockLu`]
/// does not take it.
// ponytail: it cannot hold back an `Xgeev` call of another library.
fn exclusive() -> MutexGuard<'static, ()> {
    static CALLS: Mutex<()> = Mutex::new(());
    CALLS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The buffers of one block of `order`.
pub(super) struct GeevJob<'a, D: CudaScalar> {
    pub(super) order: usize,
    /// The block, column by column; overwritten.
    pub(super) matrix: Span<'a, D>,
    /// The eigenvalues, a real and an imaginary part each.
    pub(super) values: Span<'a, D::Real>,
    /// As many elements as `matrix`.
    pub(super) vectors: Option<Span<'a, D>>,
    pub(super) info: Span<'a, i32>,
}

/// What `Xgeev` needs beside the buffers of its blocks: the size on the device
/// and the pinned memory on the Host.
///
/// Made before the session that solves: pinned memory comes from the runtime,
/// whose lock a session holds ([`in_session`]).
pub(super) struct GeevWorkspace {
    vectors: bool,
    device: usize,
    /// None after a barrier failed.
    host: Option<PinnedHostBuffer>,
}

impl GeevWorkspace {
    /// Enough for blocks of each of `orders`, with eigenvectors or without.
    /// cuSOLVER takes a larger workspace than it asks for.
    pub(super) fn new<D: CudaScalar>(
        ctx: &mut CudaDenseContext,
        orders: impl IntoIterator<Item = usize>,
        vectors: bool,
    ) -> Result<Self, DenseError> {
        let query = |session: &mut Session<'_>| largest::<D>(session, orders, vectors);
        let (device, host) = in_session(ctx, OP, query)?;
        let host = PinnedHostBuffer::new(&ctx.runtime, host.max(1));
        Ok(Self {
            vectors,
            device,
            host: Some(host.map_err(|failure| cuda_error(OP, failure))?),
        })
    }
}

/// The largest device and Host workspace that `Xgeev` asks for blocks of
/// `orders`, in bytes.
#[allow(unsafe_code)]
fn largest<D: CudaScalar>(
    session: &Session<'_>,
    orders: impl IntoIterator<Item = usize>,
    vectors: bool,
) -> TfResult<(usize, usize)> {
    let mut solver = session.resource(SolverHandle::create)?;
    solver.bind(session.stream().raw_handle())?;
    let (matrix, values) = data_types::<D>()?;
    let (mut device, mut host) = (0, 0);
    for order in orders {
        let n = order as i64;
        let mut bytes = (0, 0);
        let _exclusive = exclusive();
        // SAFETY: the handles are live in the current context; the query
        // writes the two sizes and reads no matrix, so the data pointers
        // may be null.
        let status = unsafe {
            cusolver::cusolverDnXgeev_bufferSize(
                solver.handle,
                solver.params,
                cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                eig_mode(vectors),
                n,
                matrix,
                std::ptr::null(),
                n,
                values,
                std::ptr::null(),
                matrix,
                std::ptr::null(),
                1,
                matrix,
                std::ptr::null(),
                if vectors { n } else { 1 },
                matrix,
                &mut bytes.0,
                &mut bytes.1,
            )
        };
        check("cusolverDnXgeev_bufferSize", status)?;
        device = device.max(bytes.0);
        host = host.max(bytes.1);
    }
    Ok((device, host))
}

/// The `Xgeev` calls of one session.
pub(super) struct Geev<'a> {
    workspace: &'a mut GeevWorkspace,
    device: Span<'a, u8>,
}

impl<'a> Geev<'a> {
    pub(super) fn new<'s: 'a>(
        session: &Session<'s>,
        workspace: &'a mut GeevWorkspace,
    ) -> TfResult<Self> {
        let device = Span::scratch(session, workspace.device.max(1))?;
        Ok(Self { workspace, device })
    }

    /// Solves `job` and waits for it. Whether it converged is `info`'s to say.
    ///
    /// The spans of `job` must not overlap.
    #[allow(unsafe_code)]
    pub(super) fn solve<D: CudaScalar>(
        &mut self,
        session: &Session<'_>,
        job: &GeevJob<'_, D>,
    ) -> TfResult<()> {
        let n = job.order;
        let entries = n * n;
        let (matrix, values) = data_types::<D>()?;
        let (a, w) = (job.matrix.elements(entries)?, job.values.elements(2 * n)?);
        let (v, ldv) = match (self.workspace.vectors, job.vectors) {
            (true, Some(vectors)) => (vectors.elements(entries)?, n as i64),
            (false, None) => (std::ptr::null_mut(), 1),
            _ => return Err(error("eigenvectors without a buffer, or the reverse")),
        };
        let info = job.info.elements(1)?;
        let device_bytes = self.workspace.device;
        let device = self.device.elements(device_bytes)?;
        let vectors = eig_mode(self.workspace.vectors);
        let workspace = self.workspace.host.as_mut();
        let workspace = workspace.ok_or_else(|| error("the workspace is lost"))?;
        let workspace = workspace.as_mut_slice();
        let mut solver = session.resource(SolverHandle::create)?;
        solver.bind(session.stream().raw_handle())?;
        let exclusive = exclusive();
        // SAFETY: the handles are this engine's, bound to the session's stream
        // with its context current (raw scope). `D` is layout-identical to the
        // element type `matrix` names, and `values` names the complex type of
        // two `D::Real`. The spans hold the `n * n` elements of `a` and, when
        // it is not null, of `v` (leading dimension `n`), the `n` values and
        // the one status word, are writable and do not overlap (this
        // function's contract); left eigenvectors are not asked for, so their
        // pointer is not used. Both workspaces are at least as large as the
        // query for this order and mode asked (`GeevWorkspace::new` takes the
        // largest). The host one is borrowed exclusively, and the barrier below
        // ends every use of it before it is lent again or freed; the device
        // buffers live to the end of the session or longer.
        let status = unsafe {
            cusolver::cusolverDnXgeev(
                solver.handle,
                solver.params,
                cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                vectors,
                n as i64,
                matrix,
                a.cast::<c_void>(),
                n as i64,
                values,
                w.cast::<c_void>(),
                matrix,
                std::ptr::null_mut(),
                1,
                matrix,
                v.cast::<c_void>(),
                ldv,
                matrix,
                device.cast::<c_void>(),
                device_bytes,
                workspace.as_mut_ptr().cast::<c_void>(),
                workspace.len(),
                info,
            )
        };
        if let Err(failure) = session.synchronize() {
            // Nothing says that the call has ended, so the memory it may still
            // use is never freed.
            std::mem::forget(self.workspace.host.take());
            return Err(failure);
        }
        drop(exclusive);
        check("cusolverDnXgeev", status)
    }
}

const LU_OP: &str = "cuda_block_lu";

/// Refuses a machine without a cuSOLVER that has the calls of [`BlockLu`].
pub(super) fn require_lu() -> Result<(), DenseError> {
    static FOUND: OnceLock<Result<(), String>> = OnceLock::new();
    let symbols = [
        "cusolverDnSgetrf",
        "cusolverDnSgetrf_bufferSize",
        "cusolverDnSgetrs",
        "cusolverDnDgetrf",
        "cusolverDnDgetrf_bufferSize",
        "cusolverDnDgetrs",
        "cusolverDnCgetrf",
        "cusolverDnCgetrf_bufferSize",
        "cusolverDnCgetrs",
        "cusolverDnZgetrf",
        "cusolverDnZgetrf_bufferSize",
        "cusolverDnZgetrs",
    ];
    let found = FOUND.get_or_init(|| find(&symbols)).clone();
    found.map_err(|reason| DenseError::Unsupported {
        op: LU_OP,
        message: format!("the LU of one CUDA block needs cusolverDn<t>getrf: {reason}"),
    })
}

/// `$call(getrf_bufferSize, getrf, getrs, element)` for the payload `$D`.
macro_rules! lu_dispatch {
    ($D:ty, $call:ident) => {
        match <$D>::DTYPE {
            DenseDType::F32 => $call!(
                cusolverDnSgetrf_bufferSize,
                cusolverDnSgetrf,
                cusolverDnSgetrs,
                f32
            ),
            DenseDType::F64 => $call!(
                cusolverDnDgetrf_bufferSize,
                cusolverDnDgetrf,
                cusolverDnDgetrs,
                f64
            ),
            DenseDType::C32 => $call!(
                cusolverDnCgetrf_bufferSize,
                cusolverDnCgetrf,
                cusolverDnCgetrs,
                cusolver::cuComplex
            ),
            DenseDType::C64 => $call!(
                cusolverDnZgetrf_bufferSize,
                cusolverDnZgetrf,
                cusolverDnZgetrs,
                cusolver::cuDoubleComplex
            ),
            _ => return Err(runtime_error(LU_OP, "payload dtype".into())),
        }
    };
}

/// One system `a x = b`, whose buffers do not overlap.
pub(super) struct LuJob<'a, D> {
    pub(super) order: i32,
    pub(super) nrhs: i32,
    /// `a`, column by column, then its factors.
    pub(super) matrix: Span<'a, D>,
    /// `b`, column by column, then `x`.
    pub(super) rhs: Span<'a, D>,
    pub(super) pivots: Span<'a, i32>,
}

/// cuSOLVER's `getrf` and `getrs` on one block after the other.
///
/// Why not `Xgetrf`: its 64-bit pivots and Host workspace serve orders above
/// `i32::MAX`, which the batched call refuses too.
pub(super) struct BlockLu<'a, D> {
    workspace: Span<'a, D>,
}

impl<'a, D: CudaScalar> BlockLu<'a, D> {
    /// With one workspace, which is enough for a block of each of `orders`.
    /// `matrix` is any buffer; it is not read.
    #[allow(unsafe_code)]
    pub(super) fn new<'s: 'a>(
        session: &Session<'s>,
        orders: impl IntoIterator<Item = i32>,
        matrix: Span<'_, D>,
    ) -> TfResult<Self> {
        let mut largest = 1;
        for n in orders {
            let mut solver = session.resource(SolverHandle::create)?;
            solver.bind(session.stream().raw_handle())?;
            let a = matrix.elements(n as usize * n as usize)?;
            let mut len = 0;
            macro_rules! query {
                ($size:ident, $getrf:ident, $getrs:ident, $t:ty) => {
                    // SAFETY: the handle is live in the current context (raw
                    // scope). `D` is layout-identical to the element type, and
                    // `a` addresses `n * n` of it. The query writes one Host
                    // integer.
                    unsafe { cusolver::$size(solver.handle, n, n, a.cast::<$t>(), n, &mut len) }
                };
            }
            let status = lu_dispatch!(D, query);
            check("cusolverDn<t>getrf_bufferSize", status)?;
            let len = usize::try_from(len)
                .map_err(|_| runtime_error(LU_OP, format!("a workspace of {len} elements")))?;
            largest = largest.max(len);
        }
        let workspace = Span::scratch(session, largest)?;
        Ok(Self { workspace })
    }

    /// Submits the factorization of `job`, whose status goes to `info`: it is
    /// 0 for a success.
    #[allow(unsafe_code)]
    pub(super) fn factor(
        &self,
        session: &Session<'_>,
        job: &LuJob<'_, D>,
        info: Span<'_, i32>,
    ) -> TfResult<()> {
        let n = job.order;
        let rows = n as usize;
        let a = job.matrix.elements(rows * rows)?;
        let pivots = job.pivots.elements(rows)?;
        let info = info.elements(1)?;
        let workspace = self.workspace.elements(1)?;
        let mut solver = session.resource(SolverHandle::create)?;
        solver.bind(session.stream().raw_handle())?;
        macro_rules! submit {
            ($size:ident, $getrf:ident, $getrs:ident, $t:ty) => {
                // SAFETY: the handle is this engine's, bound to the session's
                // stream with its context current (raw scope). `D` is
                // layout-identical to the element type. The spans hold the
                // `n * n` elements of `a` (leading dimension `n`), the `n`
                // pivots and the status word, are writable and do not overlap
                // (`LuJob`). The workspace is what the query asked for this
                // order or more (`new` takes the largest), and the jobs use it
                // one after the other in stream order. Every buffer outlives
                // the work: tenferro frees in the stream's order.
                unsafe {
                    cusolver::$getrf(
                        solver.handle,
                        n,
                        n,
                        a.cast::<$t>(),
                        n,
                        workspace.cast::<$t>(),
                        pivots,
                        info,
                    )
                }
            };
        }
        let status = lu_dispatch!(D, submit);
        check("cusolverDn<t>getrf", status)
    }

    /// Submits the solve of `job`, which [`Self::factor`] has factored with the
    /// status 0. `info` takes the status, which reports a wrong argument only.
    #[allow(unsafe_code)]
    pub(super) fn solve(
        &self,
        session: &Session<'_>,
        job: &LuJob<'_, D>,
        info: Span<'_, i32>,
    ) -> TfResult<()> {
        let (n, nrhs) = (job.order, job.nrhs);
        let [rows, cols] = [n, nrhs].map(|extent| extent as usize);
        let a = job.matrix.elements(rows * rows)?;
        let x = job.rhs.elements(rows * cols)?;
        let pivots = job.pivots.elements(rows)?;
        let info = info.elements(1)?;
        let mut solver = session.resource(SolverHandle::create)?;
        solver.bind(session.stream().raw_handle())?;
        macro_rules! submit {
            ($size:ident, $getrf:ident, $getrs:ident, $t:ty) => {
                // SAFETY: as in `factor`, for the `n * nrhs` elements of `x`
                // too. The pivots are those of a successful factorization, so
                // they are rows of `a`, and `getrs` swaps rows of `x` only.
                unsafe {
                    cusolver::$getrs(
                        solver.handle,
                        cublasOperation_t::CUBLAS_OP_N,
                        n,
                        nrhs,
                        a.cast::<$t>(),
                        n,
                        pivots,
                        x.cast::<$t>(),
                        n,
                        info,
                    )
                }
            };
        }
        let status = lu_dispatch!(D, submit);
        check("cusolverDn<t>getrs", status)
    }
}

fn eig_mode(vectors: bool) -> cusolverEigMode_t {
    match vectors {
        true => cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        false => cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
    }
}

/// The types of a matrix of `D` and of its eigenvalues, complex for a real
/// matrix too.
fn data_types<D: CudaScalar>() -> TfResult<(cudaDataType, cudaDataType)> {
    use cudaDataType::*;
    match D::DTYPE {
        DenseDType::F32 => Ok((CUDA_R_32F, CUDA_C_32F)),
        DenseDType::F64 => Ok((CUDA_R_64F, CUDA_C_64F)),
        DenseDType::C32 => Ok((CUDA_C_32F, CUDA_C_32F)),
        DenseDType::C64 => Ok((CUDA_C_64F, CUDA_C_64F)),
        _ => Err(error("payload dtype")),
    }
}

/// The kernel that finishes eigenvectors, indexed by
/// [`CudaScalar::OPERAND_SLOT`].
pub(super) struct EigVectorKernel;

impl KernelSource for EigVectorKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_eig_vectors.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("eig_vectors.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_eig_vectors_f32",
        "symtn_eig_vectors_f64",
        "symtn_eig_vectors_c32",
        "symtn_eig_vectors_c64",
    ];
}

/// One column of the eigenvectors of a block and its eigenvalue.
pub(super) struct Column<'a, D, E> {
    pub(super) order: usize,
    /// The block, `order * order` elements.
    pub(super) matrix: Span<'a, D>,
    /// The solver's vector: `re`, plus the unit imaginary number times `sign`
    /// times `im` for one of a complex pair of a real block.
    pub(super) re: Span<'a, D>,
    pub(super) im: Option<(Span<'a, D>, f64)>,
    pub(super) value: Complex64,
    /// The largest residual that is accepted, over the block's Frobenius norm.
    pub(super) bound: f64,
    /// Where the vector goes.
    pub(super) vector: Span<'a, E>,
    /// Where the value goes.
    pub(super) diagonal: Span<'a, E>,
}

/// The kernel's table: ten words per [`Column`], the fields of `Column` in
/// `eig_vectors.cu`.
pub(super) struct Columns<'a, D, E> {
    words: Vec<u64>,
    columns: std::marker::PhantomData<Column<'a, D, E>>,
}

const COLUMN_WORDS: usize = 10;

impl<'a, D: CudaScalar, E: CudaScalar<Real = D::Real>> Columns<'a, D, E> {
    pub(super) fn new() -> TfResult<Self> {
        if !E::IS_COMPLEX {
            return Err(error("eigenvectors are complex"));
        }
        Ok(Self {
            words: Vec::new(),
            columns: std::marker::PhantomData,
        })
    }

    pub(super) fn push(&mut self, column: &Column<'a, D, E>) -> TfResult<()> {
        let n = column.order;
        let (im, sign) = match column.im {
            Some((im, sign)) => (im.elements(n)? as u64, sign),
            None => (0, 0.0),
        };
        self.words.extend([
            column.matrix.elements(n * n)? as u64,
            column.re.elements(n)? as u64,
            im,
            column.vector.elements(n)? as u64,
            column.diagonal.elements(1)? as u64,
            n as u64,
            sign.to_bits(),
            column.value.re.to_bits(),
            column.value.im.to_bits(),
            column.bound.to_bits(),
        ]);
        Ok(())
    }

    /// The size of the upload.
    pub(super) fn bytes(&self) -> usize {
        size_of_val(&self.words[..])
    }

    /// Writes every column and its value, and to `flags` one word per column:
    /// 0, or what the kernel refuses.
    ///
    /// The vectors and the values of the columns must not overlap each other
    /// or what any column reads.
    #[allow(unsafe_code)]
    pub(super) fn launch(
        &self,
        session: &Session<'_>,
        capability: CudaComputeCapability,
        flags: Span<'_, i32>,
    ) -> TfResult<()> {
        let count = self.words.len() / COLUMN_WORDS;
        let grid = i32::try_from(count).map_err(|_| error("too many eigenvectors"))? as u32;
        if grid == 0 {
            return Ok(());
        }
        let bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let table = session.upload_bytes(&bytes, OP)?;
        let mut args = [
            table.with_ptr(|pointer| pointer as u64),
            flags.elements(count)? as u64,
        ];
        let module = session.resource(|| KernelModule::<EigVectorKernel>::load(capability))?;
        let mut params = [(&raw mut args).cast::<c_void>()];
        // SAFETY: the function is the entry of this engine's module for this
        // payload (the resource store is per engine, and the raw scope makes
        // its context current); `params` holds one pointer to two addresses,
        // the layout of the entry's `Args<T>`, alive for this call. The table
        // has `grid` columns, whose addresses `push` took from spans that hold
        // the elements the kernel touches: `n * n` of the block, `n` of each
        // vector, one value; `im` is null when absent and then never read.
        // Thread block `c` writes column `c`, its value and flag `c` alone,
        // one thread per element, and reads the column back after a barrier;
        // no other block touches them (this function's contract). The stream
        // is the session's, so every buffer outlives the work (tenferro frees
        // in stream order).
        unsafe {
            nvrtc_module::launch(
                OP,
                module.function(D::OPERAND_SLOT),
                (grid, 1, 1),
                0,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    }
}
