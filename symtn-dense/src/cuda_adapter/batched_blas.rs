//! cuBLAS's batched routines over blocks of the engine's buffers, on
//! tenferro's stream through the public raw session and the engine's one
//! cuBLAS handle, and the launches of the kernel that reads the factors of the
//! batched QR through the same address tables.
//!
//! The `unsafe` code of the batched LU and QR is here: the payload copy
//! ([`copy`]), the vendor calls ([`Table::submit`]) and the kernel launch
//! ([`Table::launch_qr`]). They rest on two types that only this module can
//! make: a [`Span`] is elements inside a live allocation of the session, and a
//! [`Table`] holds the addresses of blocks proved inside their span.

use std::ffi::c_void;
use std::marker::PhantomData;

use tenferro_gpu::cuda::cudarc::cublas::sys as cublas;
use tenferro_gpu::cuda::raw::Session;
use tenferro_gpu::cuda::CudaComputeCapability;

use super::gemm::{cublas_check, BlasOp, CublasHandle};
use super::nvrtc_module::{self, KernelModule, KernelSource};
use super::raw_session::{runtime_error, TfResult};
use super::*;

const OP: &str = "cuda_batched_blas";

fn error(message: impl Into<String>) -> tenferro_tensor::Error {
    runtime_error(OP, message.into())
}

/// `len` elements of `T` inside one allocation of the session's engine, which
/// is borrowed for `'a` or lives as long as the session.
#[derive(Debug)]
pub(super) struct Span<'a, T> {
    address: u64,
    len: usize,
    allocation: PhantomData<&'a T>,
}

impl<T> Clone for Span<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Span<'_, T> {}

impl<'a, T> Span<'a, T> {
    fn new(pointer: *mut c_void, bytes: usize, len: usize) -> TfResult<Self> {
        match len.checked_mul(size_of::<T>()) {
            Some(need) if need <= bytes => Ok(Self {
                address: pointer as u64,
                len,
                allocation: PhantomData,
            }),
            _ => Err(error("a buffer exceeds its allocation")),
        }
    }

    /// The first `len` elements of a payload that the caller only reads.
    pub(super) fn read(
        session: &Session<'_>,
        storage: &'a CudaDenseStorage,
        len: usize,
    ) -> TfResult<Self>
    where
        T: CudaScalar,
    {
        let typed = T::typed(&storage.tensor).ok_or_else(|| error("payload dtype"))?;
        let tensor = session.tensor(typed)?;
        Self::new(tensor.raw_ptr(), tensor.byte_len(), len)
    }

    /// The first `len` elements of a payload.
    pub(super) fn write(
        session: &Session<'_>,
        storage: &'a mut CudaDenseStorage,
        len: usize,
    ) -> TfResult<Self>
    where
        T: CudaScalar,
    {
        let typed = T::typed(&storage.tensor).ok_or_else(|| error("payload dtype"))?;
        Self::tensor(session, typed, len)
    }

    /// The first `len` elements of a tensor of this session.
    pub(super) fn tensor(
        session: &Session<'_>,
        tensor: &'a TypedTensor<T>,
        len: usize,
    ) -> TfResult<Self>
    where
        T: TenferroScalar,
    {
        let tensor = session.tensor_mut(tensor)?;
        Self::new(tensor.raw_ptr(), tensor.byte_len(), len)
    }

    /// `len` new elements with no defined contents, freed after the session's
    /// work.
    pub(super) fn scratch<'s: 'a>(session: &Session<'s>, len: usize) -> TfResult<Self> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| error("the scratch size overflows"))?;
        session
            .alloc_bytes_uninit(bytes, OP)?
            .with_ptr(|pointer| Self::new(pointer, bytes, len))
    }

    /// The `len` elements from `start` on.
    pub(super) fn at(self, start: usize, len: usize) -> TfResult<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(error("a block lies outside its buffer"));
        }
        Ok(Self {
            address: self.address + (start * size_of::<T>()) as u64,
            len,
            ..self
        })
    }

    /// The same memory as integers, as many as fit.
    pub(super) fn integers(self) -> Span<'a, i32>
    where
        T: CudaScalar,
    {
        Span {
            address: self.address,
            len: self.len * size_of::<T>() / size_of::<i32>(),
            allocation: PhantomData,
        }
    }

    fn pointer(self) -> *mut T {
        self.address as usize as *mut T
    }
}

/// Copies `from` over `to`, two payloads of one length.
#[allow(unsafe_code)]
pub(super) fn copy<D: CudaScalar>(
    session: &Session<'_>,
    to: Span<'_, D>,
    from: Span<'_, D>,
) -> TfResult<()> {
    if to.len != from.len {
        return Err(error("a copy between buffers of two lengths"));
    }
    // SAFETY: both spans lie inside registered allocations of this runtime.
    // They do not overlap: `from` is borrowed shared and `to` exclusively or
    // from the scratch, so they are of distinct storages. The copy runs on the
    // session's stream, in whose order tenferro frees.
    unsafe {
        session.copy_bytes(
            to.pointer().cast::<c_void>(),
            from.pointer().cast::<c_void>(),
            to.len * size_of::<D>(),
            OP,
        )
    }
}

/// The jobs `start .. start + count` of a group of blocks in a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Blocks {
    group: usize,
    start: usize,
    count: usize,
}

impl Blocks {
    /// The `count` jobs from job `start` of these on.
    pub(super) fn part(self, start: usize, count: usize) -> Self {
        Self {
            start: self.start + start,
            count,
            ..self
        }
    }
}

/// Blocks of one shape: the place of their addresses in the table.
#[derive(Clone, Copy)]
struct Group {
    first: usize,
    count: usize,
    rows: usize,
    cols: usize,
}

/// The addresses of all blocks of one call, one group per operand and shape:
/// built on the Host, then uploaded once.
pub(super) struct Addresses<'a, D> {
    addresses: Vec<u64>,
    groups: Vec<Group>,
    buffers: PhantomData<Span<'a, D>>,
}

impl<'a, D: CudaScalar> Addresses<'a, D> {
    pub(super) fn new() -> Self {
        Self {
            addresses: Vec::new(),
            groups: Vec::new(),
            buffers: PhantomData,
        }
    }

    /// One compact column-major `rows x cols` block of `span` at each of
    /// `offsets`. The blocks of an operand that a call writes must be disjoint.
    pub(super) fn push(
        &mut self,
        span: Span<'a, D>,
        [rows, cols]: [usize; 2],
        offsets: impl IntoIterator<Item = usize>,
    ) -> TfResult<Blocks> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| error("a block's size overflows"))?;
        let first = self.addresses.len();
        for offset in offsets {
            self.addresses.push(span.at(offset, len)?.address);
        }
        let count = self.addresses.len() - first;
        self.groups.push(Group {
            first,
            count,
            rows,
            cols,
        });
        Ok(Blocks {
            group: self.groups.len() - 1,
            start: 0,
            count,
        })
    }

    /// The size of the upload.
    pub(super) fn bytes(&self) -> usize {
        size_of_val(&self.addresses[..])
    }

    pub(super) fn upload(self, session: &Session<'_>) -> TfResult<Table<'a, D>> {
        let bytes: Vec<u8> = self
            .addresses
            .iter()
            .flat_map(|a| a.to_ne_bytes())
            .collect();
        let address = session
            .upload_bytes(&bytes, OP)?
            .with_ptr(|pointer| pointer as u64);
        Ok(Table {
            address,
            groups: self.groups,
            buffers: PhantomData,
        })
    }
}

/// One batched vendor call. An `a` is overwritten where the routine works in
/// place.
#[derive(Clone, Copy)]
pub(super) enum Routine<'a, D> {
    /// LU with partial pivoting of the square blocks `a` in place, with
    /// `order` pivots and one status per job.
    Getrf {
        a: Blocks,
        pivots: Span<'a, i32>,
        status: Span<'a, i32>,
    },
    /// The inverses `x` from [`Self::Getrf`]'s factors, and one status per
    /// job.
    Getri {
        a: Blocks,
        pivots: Span<'a, i32>,
        x: Blocks,
        status: Span<'a, i32>,
    },
    /// The solutions of `a x = b` from [`Self::Getrf`]'s factors, over `b`.
    Getrs {
        a: Blocks,
        pivots: Span<'a, i32>,
        b: Blocks,
    },
    /// The QR of `a` in place, as reflectors and `R`, with the reflectors'
    /// `min(rows, cols)` scalars in `tau`.
    Geqrf { a: Blocks, tau: Blocks },
    /// `c += alpha op(a) op(b)`.
    Gemm {
        alpha: D,
        a: (BlasOp, Blocks),
        b: (BlasOp, Blocks),
        c: Blocks,
    },
    /// The solutions of `u x = b` over `b`, `u` the upper triangle of `a` with
    /// its diagonal.
    Trsm { a: Blocks, b: Blocks },
}

impl<D> Routine<'_, D> {
    fn name(&self) -> &'static str {
        match self {
            Self::Getrf { .. } => "cublas<t>getrfBatched",
            Self::Getri { .. } => "cublas<t>getriBatched",
            Self::Getrs { .. } => "cublas<t>getrsBatched",
            Self::Geqrf { .. } => "cublas<t>geqrfBatched",
            Self::Gemm { .. } => "cublas<t>gemmBatched",
            Self::Trsm { .. } => "cublas<t>trsmBatched",
        }
    }
}

/// An operand of a vendor call: its address array and its extents.
#[derive(Clone, Copy)]
struct Operand {
    addresses: usize,
    count: i32,
    rows: i32,
    cols: i32,
}

fn int(value: usize) -> TfResult<i32> {
    i32::try_from(value).map_err(|_| error("an extent exceeds the i32 range of cuBLAS"))
}

fn blas_op(op: BlasOp) -> cublas::cublasOperation_t {
    match op {
        BlasOp::N => cublas::cublasOperation_t::CUBLAS_OP_N,
        BlasOp::T => cublas::cublasOperation_t::CUBLAS_OP_T,
        BlasOp::C => cublas::cublasOperation_t::CUBLAS_OP_C,
    }
}

/// The uploaded [`Addresses`].
pub(super) struct Table<'a, D> {
    address: u64,
    groups: Vec<Group>,
    buffers: PhantomData<Span<'a, D>>,
}

impl<D: CudaScalar> Table<'_, D> {
    fn group(&self, blocks: Blocks) -> TfResult<Group> {
        let own = self.groups.get(blocks.group).copied();
        own.filter(|own| {
            let end = blocks.start.checked_add(blocks.count);
            end.is_some_and(|end| end <= own.count)
        })
        .map(|own| Group {
            first: own.first + blocks.start,
            count: blocks.count,
            ..own
        })
        .ok_or_else(|| error("blocks outside their table"))
    }

    /// The device address of the address array of `group`.
    fn array(&self, group: Group) -> u64 {
        self.address + (group.first * size_of::<u64>()) as u64
    }

    fn operand(&self, blocks: Blocks) -> TfResult<Operand> {
        let group = self.group(blocks)?;
        Ok(Operand {
            addresses: self.array(group) as usize,
            count: int(group.count)?,
            rows: int(group.rows)?,
            cols: int(group.cols)?,
        })
    }

    /// Submits `routine` on `session`'s stream. The extents of its operands
    /// must match, or nothing is submitted.
    ///
    /// The blocks that the routine writes must be disjoint, from each other and
    /// from those it reads; the plans of the batched LU and QR prove it.
    #[allow(unsafe_code)]
    pub(super) fn submit(&self, session: &Session<'_>, routine: Routine<'_, D>) -> TfResult<()> {
        let stream = session.stream().raw_handle();
        let mut handle = session.resource(|| CublasHandle::create(stream))?;
        handle.bind(stream)?;
        let handle = handle.handle;
        let name = routine.name();
        let require = |matches: bool| match matches {
            true => Ok(()),
            false => Err(error(format!("{name}: the operands do not match"))),
        };
        let integers = |span: Span<'_, i32>, each: i32, count: i32| {
            let need = (each as usize).checked_mul(count as usize);
            require(need.is_some_and(|need| need <= span.len)).map(|()| span.pointer())
        };
        // Written before the vendor call returns.
        let mut refused = 0i32;
        let info: *mut i32 = &mut refused;
        macro_rules! dispatch {
            ($t:ty, $getrf:ident, $getri:ident, $getrs:ident, $geqrf:ident, $gemm:ident, $trsm:ident) => {{
                let read = |x: Operand| x.addresses as *const *const $t;
                let write = |x: Operand| x.addresses as *const *mut $t;
                let one = D::ONE;
                let one = (&raw const one).cast::<$t>();
                match routine {
                    Routine::Getrf { a, pivots, status } => {
                        let a = self.operand(a)?;
                        require(a.rows == a.cols)?;
                        let pivots = integers(pivots, a.rows, a.count)?;
                        let status = integers(status, 1, a.count)?;
                        // SAFETY: see below.
                        unsafe {
                            cublas::$getrf(
                                handle,
                                a.rows,
                                write(a),
                                a.rows,
                                pivots,
                                status,
                                a.count,
                            )
                        }
                    }
                    Routine::Getri {
                        a,
                        pivots,
                        x,
                        status,
                    } => {
                        let (a, x) = (self.operand(a)?, self.operand(x)?);
                        require((a.rows, a.rows) == (a.cols, x.cols))?;
                        require((a.rows, a.count) == (x.rows, x.count))?;
                        let pivots = integers(pivots, a.rows, a.count)?;
                        let status = integers(status, 1, a.count)?;
                        // SAFETY: see below.
                        unsafe {
                            cublas::$getri(
                                handle,
                                a.rows,
                                read(a),
                                a.rows,
                                pivots,
                                write(x),
                                x.rows,
                                status,
                                a.count,
                            )
                        }
                    }
                    Routine::Getrs { a, pivots, b } => {
                        let (a, b) = (self.operand(a)?, self.operand(b)?);
                        require((a.rows, a.rows, a.count) == (a.cols, b.rows, b.count))?;
                        let pivots = integers(pivots, a.rows, a.count)?;
                        let none = blas_op(BlasOp::N);
                        // SAFETY: see below.
                        unsafe {
                            cublas::$getrs(
                                handle,
                                none,
                                a.rows,
                                b.cols,
                                read(a),
                                a.rows,
                                pivots,
                                write(b),
                                b.rows,
                                info,
                                a.count,
                            )
                        }
                    }
                    Routine::Geqrf { a, tau } => {
                        let (a, tau) = (self.operand(a)?, self.operand(tau)?);
                        let reflectors = (a.rows.min(a.cols), 1, a.count);
                        require((tau.rows, tau.cols, tau.count) == reflectors)?;
                        // SAFETY: see below.
                        unsafe {
                            cublas::$geqrf(
                                handle,
                                a.rows,
                                a.cols,
                                write(a),
                                a.rows,
                                write(tau),
                                info,
                                a.count,
                            )
                        }
                    }
                    Routine::Gemm { alpha, a, b, c } => {
                        let ops = [a.0, b.0].map(blas_op);
                        let (transposed, [a, b]) = (
                            [a.0, b.0].map(|op| op != BlasOp::N),
                            [self.operand(a.1)?, self.operand(b.1)?],
                        );
                        let c = self.operand(c)?;
                        let extents = |x: Operand, transposed: bool| match transposed {
                            true => (x.cols, x.rows),
                            false => (x.rows, x.cols),
                        };
                        let (m, k) = extents(a, transposed[0]);
                        require(extents(b, transposed[1]) == (k, c.cols) && m == c.rows)?;
                        require((a.count, b.count) == (c.count, c.count))?;
                        let alpha = (&raw const alpha).cast::<$t>();
                        // SAFETY: see below.
                        unsafe {
                            cublas::$gemm(
                                handle,
                                ops[0],
                                ops[1],
                                m,
                                c.cols,
                                k,
                                alpha,
                                read(a),
                                a.rows,
                                read(b),
                                b.rows,
                                one,
                                write(c),
                                c.rows,
                                c.count,
                            )
                        }
                    }
                    Routine::Trsm { a, b } => {
                        let (a, b) = (self.operand(a)?, self.operand(b)?);
                        require((a.rows, a.rows, a.count) == (a.cols, b.rows, b.count))?;
                        // SAFETY: see below.
                        unsafe {
                            cublas::$trsm(
                                handle,
                                cublas::cublasSideMode_t::CUBLAS_SIDE_LEFT,
                                cublas::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                                blas_op(BlasOp::N),
                                cublas::cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
                                b.rows,
                                b.cols,
                                one,
                                read(a),
                                a.rows,
                                write(b),
                                b.rows,
                                b.count,
                            )
                        }
                    }
                }
            }};
        }
        // SAFETY (every arm): `handle` is this engine's live handle, bound to
        // the session's stream, with its context current (raw scope) and host
        // scalars. `D` is the payload of every block (`Span` is typed) and is
        // layout-identical to the entry's element type selected by `D::DTYPE`.
        // Each operand is `count` consecutive entries of the uploaded address
        // array, and each entry addresses a compact `rows x cols` block
        // (leading dimension `rows`) that `Addresses::push` proved inside its
        // buffer; the arms check that the extents and counts of the operands
        // are those the routine derives from its arguments, so it touches
        // nothing outside them. `pivots` and `status` hold the `order * count`
        // and `count` integers the LU routines access. A buffer a routine
        // writes is held exclusively or is scratch of this session, and its
        // blocks are disjoint (this function's contract), as `getri` and
        // `gemm` need of their outputs. An exactly singular matrix is factored
        // completely ("getrf still works", U with a zero on its diagonal,
        // valid row interchanges), and `trsm` does not test for one: the values
        // are then not finite, and no other memory is touched. `info`, `one`
        // and `alpha` are live host values, accessed before the call returns.
        // The work is enqueued on the session's stream, and tenferro frees in
        // that stream's order, so every buffer outlives it.
        let status = match D::DTYPE {
            DenseDType::F32 => dispatch!(
                f32,
                cublasSgetrfBatched,
                cublasSgetriBatched,
                cublasSgetrsBatched,
                cublasSgeqrfBatched,
                cublasSgemmBatched,
                cublasStrsmBatched
            ),
            DenseDType::F64 => dispatch!(
                f64,
                cublasDgetrfBatched,
                cublasDgetriBatched,
                cublasDgetrsBatched,
                cublasDgeqrfBatched,
                cublasDgemmBatched,
                cublasDtrsmBatched
            ),
            DenseDType::C32 => dispatch!(
                cublas::cuComplex,
                cublasCgetrfBatched,
                cublasCgetriBatched,
                cublasCgetrsBatched,
                cublasCgeqrfBatched,
                cublasCgemmBatched,
                cublasCtrsmBatched
            ),
            DenseDType::C64 => dispatch!(
                cublas::cuDoubleComplex,
                cublasZgetrfBatched,
                cublasZgetriBatched,
                cublasZgetrsBatched,
                cublasZgeqrfBatched,
                cublasZgemmBatched,
                cublasZtrsmBatched
            ),
            _ => cublas::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
        };
        cublas_check(name, status)?;
        match refused {
            0 => Ok(()),
            _ => Err(error(format!("{name}: info = {refused}"))),
        }
    }

    /// Launches `pass` over the jobs of `qr`, one thread block per job and
    /// column.
    #[allow(unsafe_code)]
    pub(super) fn launch_qr(
        &self,
        session: &Session<'_>,
        capability: CudaComputeCapability,
        qr: &QrBlocks,
        pass: QrPass,
    ) -> TfResult<()> {
        let a = self.group(qr.a)?;
        let (m, n, q) = (a.rows, a.cols, qr.columns.len());
        let k = m.min(n);
        let stored = |[rows, cols]: [usize; 2]| match qr.transposed {
            true => [cols, rows],
            false => [rows, cols],
        };
        let array = |blocks: Blocks, [rows, cols]: [usize; 2]| {
            let own = self.group(blocks)?;
            if (own.rows, own.cols, own.count) != (rows, cols, a.count) {
                return Err(error("the operands of a QR pass do not match"));
            }
            Ok(self.array(own))
        };
        if qr.columns.start > qr.columns.end || qr.columns.end > m {
            return Err(error("a QR has as many columns of Q as its block has rows"));
        }
        let width = match pass {
            QrPass::Load => n,
            QrPass::Factors => n.max(q),
            QrPass::Reflectors => k,
        };
        let grid = width
            .checked_mul(a.count)
            .ok_or_else(|| error("the launch size overflows"))?;
        let grid = int(grid)? as u32;
        if grid == 0 {
            return Ok(());
        }
        let mut args = QrArgs {
            source: array(qr.source, stored([m, n]))?,
            q: array(qr.q, stored([m, q]))?,
            r: match qr.r {
                Some(r) => array(r, stored([q, n]))?,
                None => 0,
            },
            a: self.array(a),
            tau: array(qr.tau, [k, 1])?,
            exponents: array(qr.exponents, [n, 1])?,
            inverse: array(qr.inverse, [k, k])?,
            solution: array(qr.solution, [k, q])?,
            rows: m as i64,
            cols: n as i64,
            first: qr.columns.start as i64,
            end: qr.columns.end as i64,
            transposed: i64::from(qr.transposed),
            width: width as i64,
        };
        let module = session.resource(|| KernelModule::<BatchedQrKernel>::load(capability))?;
        let mut params = [(&raw mut args).cast::<c_void>()];
        // SAFETY: the function is an entry of this engine's module for this
        // pass and payload (the resource store is per engine, and the raw scope
        // makes its context current); `params` holds one pointer to a `QrArgs`,
        // the layout of that entry's `Args<T>`, alive for this call. Every
        // address in it is an array of `count` addresses in the uploaded table,
        // of blocks inside their buffers (`Addresses::push`) with the extents
        // checked above, which are the kernel's; `r` is null when absent and
        // then never read. Thread block `c + width * job` writes column `c` of
        // the job's own blocks only, or row `c` of a stored transpose, one
        // thread per element, and reads what its pass does not write. A pass
        // follows the calls before it in the stream, which is the session's, so
        // every buffer outlives the work (tenferro frees in stream order).
        unsafe {
            nvrtc_module::launch(
                OP,
                module.function(4 * pass as usize + D::OPERAND_SLOT),
                (grid, 1, 1),
                0,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    }
}

/// The kernel around the batched QR (`batched_qr.cu`): its entries are indexed
/// by four times the [`QrPass`] plus [`CudaScalar::OPERAND_SLOT`].
pub(super) struct BatchedQrKernel;

impl KernelSource for BatchedQrKernel {
    const OP: &'static str = "cuda_batched_qr";
    const FILE: &'static str = "symtn_batched_qr.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("small_factor.cuh"),
        include_str!("batched_qr.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_batched_qr_load_f32",
        "symtn_batched_qr_load_f64",
        "symtn_batched_qr_load_c32",
        "symtn_batched_qr_load_c64",
        "symtn_batched_qr_factors_f32",
        "symtn_batched_qr_factors_f64",
        "symtn_batched_qr_factors_c32",
        "symtn_batched_qr_factors_c64",
        "symtn_batched_qr_reflectors_f32",
        "symtn_batched_qr_reflectors_f64",
        "symtn_batched_qr_reflectors_c32",
        "symtn_batched_qr_reflectors_c64",
    ];
}

/// A launch of the kernel; `batched_qr.cu` says what each does.
#[derive(Clone, Copy, Debug)]
pub(super) enum QrPass {
    Load = 0,
    Factors = 1,
    Reflectors = 2,
}

/// The blocks of the QR of `m x n` matrices, `k = min(m, n)`, one per job and
/// field.
pub(super) struct QrBlocks {
    /// `m x n`; stored as its transpose, as are `q` and `r`, if `transposed`.
    pub(super) source: Blocks,
    /// The `columns` of the `m x m` unitary factor.
    pub(super) q: Blocks,
    /// As many rows as `q` has columns, and `n` columns.
    pub(super) r: Option<Blocks>,
    pub(super) columns: std::ops::Range<usize>,
    pub(super) transposed: bool,
    /// Scratch `m x n`: the matrices, then their reflectors.
    pub(super) a: Blocks,
    /// The first `k` columns of `a`.
    pub(super) reflectors: Blocks,
    /// Scratch `k`.
    pub(super) tau: Blocks,
    /// Scratch `n`: the binary exponent of each column, an integer.
    pub(super) exponents: Blocks,
    /// Scratch `k x k`: the inverse of the reflectors' triangular factor.
    pub(super) inverse: Blocks,
    /// Scratch `k x columns`.
    pub(super) solution: Blocks,
}

impl QrBlocks {
    /// The `count` jobs from job `start` on.
    pub(super) fn part(&self, start: usize, count: usize) -> Self {
        let part = |blocks: Blocks| blocks.part(start, count);
        Self {
            source: part(self.source),
            q: part(self.q),
            r: self.r.map(part),
            columns: self.columns.clone(),
            transposed: self.transposed,
            a: part(self.a),
            reflectors: part(self.reflectors),
            tau: part(self.tau),
            exponents: part(self.exponents),
            inverse: part(self.inverse),
            solution: part(self.solution),
        }
    }
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `batched_qr.cu` (eight pointers as `u64`, then six `i64`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QrArgs {
    source: u64,
    q: u64,
    r: u64,
    a: u64,
    tau: u64,
    exponents: u64,
    inverse: u64,
    solution: u64,
    rows: i64,
    cols: i64,
    first: i64,
    end: i64,
    transposed: i64,
    width: i64,
}
