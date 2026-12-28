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
//! so nothing is padded. The QR kernel runs the reference algorithm (LAPACK
//! `geqr2`/`ung2r`), the EIGH kernel two-sided cyclic Jacobi and the SVD
//! kernel one-sided Jacobi (each one launch and one status read per call,
//! against a `syevd` or `gesvdj` status barrier per block), and all three
//! the Host gauge. Their only `unsafe` is the launch call, documented with
//! the invariant that makes it sound.

use std::ffi::c_void;

use super::elementwise::ensure_dtype;
use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;
use crate::cost::{CudaSmallFactorCosts, CudaSmallFactorDevice};
use crate::cuda_small_factor_table::{
    CudaEighForm, CudaQrForm, CudaSmallFactorBounds, CudaSmallFactorOp, CudaSmallFactorTableHost,
    CudaSvdForm,
};
use crate::machine_profile::{
    self, MachineProfileStatus, MachineProfileTable, SmallFactorOp, SmallFactorProfile,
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
        include_str!("small_factor.cuh"),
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

const EIGH_OP: &str = "cuda_eigh";

/// The small Hermitian EIGH kernel's source; entries as [`SmallQrKernel`]'s.
pub(super) struct SmallEighKernel;

impl KernelSource for SmallEighKernel {
    const OP: &'static str = EIGH_OP;
    const FILE: &'static str = "symtn_small_eigh.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("small_factor.cuh"),
        include_str!("small_eigh.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_small_eigh_f32",
        "symtn_small_eigh_f64",
        "symtn_small_eigh_c32",
        "symtn_small_eigh_c64",
    ];
    const DYNAMIC_SHARED: bool = true;
}

const SVD_OP: &str = "cuda_svd";

/// The small SVD kernel's source; entries as [`SmallQrKernel`]'s.
pub(super) struct SmallSvdKernel;

impl KernelSource for SmallSvdKernel {
    const OP: &'static str = SVD_OP;
    const FILE: &'static str = "symtn_small_svd.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("small_factor.cuh"),
        include_str!("small_svd.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_small_svd_f32",
        "symtn_small_svd_f64",
        "symtn_small_svd_c32",
        "symtn_small_svd_c64",
    ];
    const DYNAMIC_SHARED: bool = true;
}

/// The error label of `op`'s kernel, the one its per-block route reports.
fn op_label(op: CudaSmallFactorOp) -> &'static str {
    match op {
        CudaSmallFactorOp::Qr(_) => OP,
        CudaSmallFactorOp::Eigh(_) => EIGH_OP,
        CudaSmallFactorOp::Svd(_) => SVD_OP,
    }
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

/// The split constants for `op` at payload `D` on the context's device, in
/// order: what `set_cuda_small_factor_costs` set on the engine, the
/// device's machine-profile entry ([`crate::machine_profile`]), or the sm_80
/// entry, which other device classes use too until calibrated. The entry is
/// resolved at the engine's first call (device attribute reads, no
/// transfer) and kept in its extension store; when the device's identity
/// cannot be read, the sm_80 entry is used.
pub fn cuda_small_factor_costs<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    op: CudaSmallFactorOp,
) -> CudaSmallFactorCosts {
    #[cfg(any(test, feature = "testing"))]
    if let Some(costs) = costs_override(ctx.engine_mut()) {
        return costs;
    }
    let slot = D::OPERAND_SLOT;
    profile_tables(ctx, |tables| tables[machine_profile::op_index(op)][slot].1)
        .ok()
        .flatten()
        .unwrap_or_else(|| CudaSmallFactorCosts::sm80_for(op, slot))
}

/// Runs `f` on the engine's resolved small-factor tables, resolving them
/// first when the engine holds none.
fn profile_tables<R>(
    ctx: &mut CudaDenseContext,
    f: impl FnOnce(&machine_profile::SmallFactorTables) -> R,
) -> Result<R, DenseError> {
    let profile = match crate::engine_slot::checkout::<SmallFactorProfile>(ctx.engine_mut()) {
        Some(kept) => kept,
        None => {
            let key = device_key(ctx)?;
            SmallFactorProfile(machine_profile::with_profile(ctx.engine_mut(), |profile| {
                machine_profile::small_factor_tables(profile, &key)
            }))
        }
    };
    let result = f(&profile.0);
    crate::engine_slot::checkin(
        ctx.engine_mut(),
        profile,
        SmallFactorProfile::retained_bytes,
        SmallFactorProfile::retained_bytes,
        |_, _| {},
    );
    Ok(result)
}

/// The context's device identity ([`machine_profile::gpu_key`]).
fn device_key(ctx: &mut CudaDenseContext) -> Result<Vec<(&'static str, String)>, DenseError> {
    let device = cuda_small_factor_device(ctx)?;
    let info = ctx.runtime.device_info();
    let capability = info.compute_capability();
    let name = info.name().to_string();
    let driver = raw_session::driver_version(OP).map_err(|error| cuda_error(OP, error))?;
    Ok(machine_profile::gpu_key(
        &name,
        (capability.major, capability.minor),
        device.sms,
        device.shared_per_sm,
        driver,
    ))
}

/// The small-factor rows of [`machine_profile::machine_profile_status`];
/// `None` when `engine` is not a CUDA engine.
pub(crate) fn small_factor_profile_status(
    engine: &mut dyn Engine,
) -> Option<Vec<(MachineProfileTable, MachineProfileStatus)>> {
    let mut ctx = CudaDenseContext::new(engine).ok()?;
    let tables = profile_tables(&mut ctx, Clone::clone);
    let mut rows = Vec::with_capacity(12);
    for (index, op) in [SmallFactorOp::Qr, SmallFactorOp::Eigh, SmallFactorOp::Svd]
        .into_iter()
        .enumerate()
    {
        for (slot, dtype) in machine_profile::SLOT_DTYPES.into_iter().enumerate() {
            let status = match &tables {
                Ok(tables) => tables[index][slot].0.clone(),
                Err(error) => MachineProfileStatus::Ignored {
                    reason: format!("the device's identity cannot be read: {error}"),
                },
            };
            rows.push((MachineProfileTable::SmallFactor { op, dtype }, status));
        }
    }
    Some(rows)
}

/// Constants an engine uses in place of the sm_80 entries.
#[cfg(any(test, feature = "testing"))]
struct SmallFactorCostsOverride(CudaSmallFactorCosts);

#[cfg(any(test, feature = "testing"))]
fn costs_override(engine: &mut dyn Engine) -> Option<CudaSmallFactorCosts> {
    let kept = crate::engine_slot::checkout::<SmallFactorCostsOverride>(engine)?;
    let costs = kept.0;
    crate::engine_slot::checkin(engine, kept, |_| 0, |_| 0, |_, _| {});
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
        crate::engine_slot::checkin(
            engine,
            SmallFactorCostsOverride(costs),
            |_| 0,
            |_| 0,
            |_, _| {},
        );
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

/// The kernel parameter block; field order and layout match `SmallArgs<T>`
/// in `small_factor.cuh` (five addresses as `u64`).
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
/// the QR of the `m×n` block at `src_offset` of `source`, the columns of `Q`
/// its [`CudaQrForm`] names (`m×q`, `ld = m`) written at `left_offset` of `q`
/// and the upper trapezoid of `R` (`q×n`, `ld = q`) at `right_offset` of `r`,
/// in the Host gauge (positive diagonal: column `j < k` of `Q` and row `j` of
/// `R` scaled by the phase of `R_jj`, nothing when it is zero; the columns
/// past `k` as the reflectors leave them). A transposed form reads the block
/// from its compact transpose and writes both factors as theirs. Nothing
/// below `R`'s diagonal is written: the caller passes zeroed outputs. `r` is
/// `None` for a null basis only. `source` must hold finite values, the
/// factorizations' input contract checked before.
///
/// The algorithm is LAPACK `geqr2`/`ung2r` in the payload's lane, so `R` and
/// the first `k` columns of `Q` are the Host's to rounding for a full-rank
/// block (whose positive-diagonal QR is unique); a block whose largest entry
/// lies outside LAPACK's safe range is scaled by an exact power of two first.
/// A replay is bitwise reproducible.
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
/// shorter than the table's bounds, a missing `r` included),
/// [`DenseError::Unsupported`] for a table of another factorization, and
/// [`DenseError::Backend`] for a foreign buffer, shared factors, or a failed
/// compile, load or launch.
pub fn cuda_small_qr_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaSmallFactorTable,
    source: &CudaDenseStorage,
    q: &mut CudaDenseStorage,
    r: Option<&mut CudaDenseStorage>,
) -> Result<(), DenseError> {
    launch::<D, SmallQrKernel>(
        ctx,
        table,
        CudaSmallFactorOp::Qr(CudaQrForm::COMPACT),
        source,
        [Some(&*q), r.as_deref(), None],
    )
}

/// Every job of `table` (a [`CudaSmallFactorOp::Eigh`] table) in one launch:
/// the Hermitian eigendecomposition of the `n×n` block at `src_offset` of
/// `source`, read from its lower triangle (mirrored; the diagonal's
/// imaginary part dropped), as cuSOLVER `syevd` and the Host read it.
/// `V` (`n×n`, `ld = n`) is written at `left_offset` of `v` and the
/// eigenvalues, ascending by `total_cmp` (stable), onto the diagonal of `d`
/// from `diagonal_offset` with stride `n + 1`, in the real lane `D::Real`;
/// each eigenvector carries the Host gauge (its first entry of largest
/// `norm_sqr` real non-negative). The rest of `d` is not written: the caller
/// passes zeroed outputs. `source` must be finite and Hermitian, the
/// admission checked before.
///
/// Two-sided cyclic Jacobi (round-robin ordering) in the payload's lane, on
/// the block scaled by an exact power of two; a pair rotates when its
/// off-diagonal entry exceeds `ε·‖A‖_F/n'`, and the solve stops after a sweep
/// with no rotation, which bounds `‖off(A)‖_F ≤ ε·‖A‖_F`, or at the table's
/// sweep cap. Each job's outcome is its status word
/// ([`cuda_small_factor_statuses`]). A replay is bitwise reproducible.
///
/// A [`CudaEighForm::Values`] table takes no `v` and writes only the
/// eigenvalues, the same bits, contiguously from `diagonal_offset`, and the
/// status after them: the caller reads both with one download of `d`.
///
/// Checks and errors as [`cuda_small_qr_launch`]'s, with `d` against the
/// table's `middle` bound. Counts one `small_factor_launches`.
pub fn cuda_small_eigh_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaSmallFactorTable,
    source: &CudaDenseStorage,
    v: Option<&mut CudaDenseStorage>,
    d: &mut CudaDenseStorage,
) -> Result<(), DenseError> {
    launch::<D, SmallEighKernel>(
        ctx,
        table,
        CudaSmallFactorOp::Eigh(CudaEighForm::Full),
        source,
        [v.as_deref(), None, Some(&*d)],
    )
}

/// Every job of `table` (a [`CudaSmallFactorOp::Svd`] table) in one launch:
/// the SVD of the `m×n` block at `src_offset` of `source` in the table's
/// [`CudaSvdForm`], `U` (`m×u`, `ld = m`) written at `left_offset` of `u`,
/// `Vh` (`v×n`, `ld = v`) at `right_offset` of `vh` and the `k` singular
/// values, descending by `total_cmp` (stable), onto the diagonal of `s` from
/// `diagonal_offset` with stride `u + 1`, in the real lane `D::Real`. Each of
/// the first `k` columns of `U` carries the Host gauge (its first entry of
/// largest `norm_sqr` real non-negative) and the matching row of `Vh` the
/// inverse phase; the vectors a full form adds past `k` complete the others
/// orthonormally, in no fixed gauge. The rest of `s` is not written: the
/// caller passes zeroed outputs; a block with no element writes nothing.
/// `source` must be finite, the input contract checked before.
///
/// One-sided Jacobi on the shorter side (`A`, or `Aᴴ` for a wide block) in
/// the payload's lane, on the block scaled by an exact power of two: a pair
/// of columns rotates when both lie above the null floor `ε·‖A‖_F` and
/// their cosine exceeds the computed cosine's resolution, so the columns of
/// `U` are orthonormal for every rank (a column at the floor is completed
/// orthonormally, which moves the reconstruction by at most
/// `2√k·ε‖A‖_F`).
/// The solve stops after a sweep with no rotation, or at the table's sweep
/// cap; each job's outcome is its status word
/// ([`cuda_small_factor_statuses`]). A replay is bitwise reproducible.
///
/// A [`CudaSvdForm::Values`] table takes no `[u, vh]` and writes only the
/// singular values, the bits of the compact form, and the status, as
/// [`cuda_small_eigh_launch`] does.
///
/// Checks and errors as [`cuda_small_qr_launch`]'s, with `s` against the
/// table's `middle` bound. Counts one `small_factor_launches`.
pub fn cuda_small_svd_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaSmallFactorTable,
    source: &CudaDenseStorage,
    vectors: Option<[&mut CudaDenseStorage; 2]>,
    s: &mut CudaDenseStorage,
) -> Result<(), DenseError> {
    let [u, vh] = vectors.map_or([None; 2], |vectors| vectors.map(|factor| Some(&*factor)));
    launch::<D, SmallSvdKernel>(
        ctx,
        table,
        CudaSmallFactorOp::Svd(CudaSvdForm::Compact),
        source,
        [u, vh, Some(&*s)],
    )
}

/// The status word of every job of `table` after its launch, in job order
/// (`STATUS_*` in the low byte, the sweeps used in bits 8–15): one download
/// of the whole table (`4 + 10·J` words; tenferro downloads whole tensors),
/// counted in [`cuda_transfer_stats`]; it waits for the launch.
pub fn cuda_small_factor_statuses(
    ctx: &CudaDenseContext,
    table: &CudaSmallFactorTable,
) -> Result<Vec<i64>, DenseError> {
    let words = download_scalars::<i64>(ctx, &table.tensor)?;
    let jobs = table.jobs as usize;
    let start = crate::cuda_small_factor_table::HEADER_WORDS
        + jobs * (crate::cuda_small_factor_table::JOB_WORDS + 1);
    words
        .get(start..start + jobs)
        .map(<[i64]>::to_vec)
        .ok_or_else(|| {
            cuda_error(
                op_label(table.op),
                "the downloaded table is shorter than its jobs",
            )
        })
}

/// One launch of kernel `K` over `table` (of `op`, a QR in any form) with the
/// destination operands `[left, right, middle]` (`None` for the ones `op`
/// never writes), `middle` in the payload's real lane.
#[allow(unsafe_code)]
fn launch<D: CudaScalar, K: KernelSource>(
    ctx: &mut CudaDenseContext,
    table: &CudaSmallFactorTable,
    op: CudaSmallFactorOp,
    source: &CudaDenseStorage,
    outputs: [Option<&CudaDenseStorage>; 3],
) -> Result<(), DenseError> {
    let name = K::OP;
    if std::mem::discriminant(&table.op) != std::mem::discriminant(&op) {
        return Err(DenseError::Unsupported {
            op: name,
            message: format!("a {:?} table on the {op:?} kernel", table.op),
        });
    }
    let [left, right, middle] = outputs;
    let lane = dense_dtype_from_tenferro(<D::Real as TenferroScalar>::dtype())?;
    for (operand, dtype) in [
        (Some(source), D::DTYPE),
        (left, D::DTYPE),
        (right, D::DTYPE),
        (middle, lane),
    ] {
        let Some(operand) = operand else { continue };
        ensure_dtype(name, operand, dtype)?;
        ctx.ensure_owns(name, std::slice::from_ref(&operand))?;
    }
    let bounds = table.bounds;
    let length = |operand: Option<&CudaDenseStorage>| operand.map_or(0, CudaDenseStorage::len);
    if source.len() < bounds.src
        || length(left) < bounds.left
        || length(right) < bounds.right
        || length(middle) < bounds.middle
    {
        return Err(DenseError::OutOfBounds);
    }
    let capability = capability(ctx);
    let (jobs, shared_bytes, table_tensor) = (table.jobs, table.shared_bytes, &table.tensor);
    let error = |message: String| raw_session::runtime_error(name, message);
    in_session(ctx, name, |session| {
        let module = session.resource(|| KernelModule::<K>::load(capability))?;
        if shared_bytes > module.shared_limit() {
            return Err(error(format!(
                "{shared_bytes} bytes of shared memory per block, the device allows {}",
                module.shared_limit()
            )));
        }
        let table_typed = table_tensor
            .as_typed::<i64>()
            .ok_or_else(|| error("the small-factor table is not i64".into()))?;
        fn typed<'s, D: TenferroScalar>(
            name: &'static str,
            storage: &'s CudaDenseStorage,
        ) -> TfResult<&'s TypedTensor<D>> {
            storage
                .tensor
                .as_typed::<D>()
                .ok_or_else(|| raw_session::runtime_error(name, "payload dtype".into()))
        }
        let mut addresses = [0u64; 3];
        for (address, output) in addresses.iter_mut().zip([left, right]) {
            if let Some(output) = output {
                *address = session.tensor_mut(typed::<D>(name, output)?)?.raw_ptr() as u64;
            }
        }
        if let Some(middle) = middle {
            addresses[2] = session
                .tensor_mut(typed::<D::Real>(name, middle)?)?
                .raw_ptr() as u64;
        }
        let mut args = SmallFactorArgs {
            src: session.tensor(typed::<D>(name, source)?)?.raw_ptr() as u64,
            left: addresses[0],
            right: addresses[1],
            middle: addresses[2],
            table: session.tensor_mut(table_typed)?.raw_ptr() as u64,
        };
        let used: Vec<u64> = std::iter::once(args.src)
            .chain(addresses.into_iter().filter(|&address| address != 0))
            .collect();
        if (1..used.len()).any(|i| used[..i].contains(&used[i])) {
            return Err(error("the operands share an allocation".into()));
        }
        let mut params = [(&mut args as *mut SmallFactorArgs).cast::<c_void>()];
        // SAFETY: the function is entry `D::OPERAND_SLOT` of this engine's
        // module of `K` (the resource store is per engine, and the raw scope
        // makes its context current), opted in to `shared_limit` bytes of
        // dynamic shared memory, which `shared_bytes` does not exceed;
        // `params` holds one pointer to a `SmallFactorArgs`, the layout of
        // that entry's `SmallArgs<T>`, alive for this call; `middle` holds
        // `D::Real`, the entry's `Lane<T>::R`. Every address is
        // a registered allocation of this runtime (`Session::tensor`/
        // `tensor_mut`), the source and the outputs are distinct
        // allocations, and an output `op` never writes (`R` of a null basis
        // and the vectors of a values form among them, whose bound is then 0) is null and never touched by
        // `K`. CTA `c` reads the table's header, job and order
        // words, then only job `order[c]`: its source range (read), its
        // destination ranges (write) and its own status word (write, EIGH
        // and SVD), all within the table's bounds, checked above against the
        // operand lengths. The order section is a permutation of the jobs and the
        // builder proved the destination ranges of distinct jobs disjoint in
        // each output, so distinct CTAs write disjoint elements; within a CTA
        // every global element is one thread's, written after the barrier, of
        // the CTA or of its warp, that ends every shared-memory write it
        // reads from; every barrier is
        // reached by all threads of the CTA (each kernel's branches around
        // a barrier depend only on CTA-uniform values, and an empty EIGH or
        // SVD job returns before the first). Each CTA's shared
        // working set is its job's footprint (the builder's formula is the
        // kernel's layout), at most `shared_bytes`. The stream is the
        // session's own, so every operand outlives the work (tenferro frees
        // in stream order).
        unsafe {
            nvrtc_module::launch(
                name,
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
mod eigh_tests;
#[cfg(test)]
mod svd_tests;
#[cfg(test)]
pub(super) mod tests;
