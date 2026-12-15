//! The EIGH Hermitian admission on the caller's CUDA engine: every
//! (member, region) of one call reduced to per-tile scalars in one launch of
//! symtn's own kernel (`hermitian.cu`), downloaded once and decided on the
//! host by the rule in `cuda_hermitian`. Its only `unsafe` is the launch
//! call, documented with the invariant that makes it sound.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session};
use super::*;
use crate::cuda_hermitian::{HermitianTable, TILE_WORDS};

/// The admission kernel's source; its entries are indexed by
/// [`CudaScalar::OPERAND_SLOT`].
pub(super) struct HermitianKernel;

impl KernelSource for HermitianKernel {
    const OP: &'static str = "cuda_hermitian";
    const FILE: &'static str = "symtn_hermitian.cu";
    const SOURCE: &'static str = concat!(
        include_str!("reduce_common.cuh"),
        include_str!("hermitian.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_hermitian_f32",
        "symtn_hermitian_f64",
        "symtn_hermitian_c32",
        "symtn_hermitian_c64",
    ];
}

/// Tests packed square CUDA regions `(offset, n)` of `src` with the host EIGH
/// rule `||(A - A^H)/2||_F <= relative_tolerance * ||A||_F`, returning one
/// decision per region. The residual uses the *conjugate* transpose, so a
/// complex-symmetric non-Hermitian block is rejected.
///
/// `relative_tolerance` is the caller's resolved eigh admission tolerance
/// (symtn's `HermitianTol` at the payload's real-lane epsilon), the same one
/// the host twin `normwise_hermitian` applies.
/// The caller must supply a finite, non-negative value.
///
/// A complex entry whose modulus overflows the lane is rejected here (the
/// `hypot`-based `abs` gives infinity) but admitted by the component-scaled
/// host twin. That disagreement is on the safe side and predates the power
/// of two normalizer; it is why the device tests' scale window stops at
/// `2^(MAX_EXP - 4)`.
///
/// Each tile of 1024 elements is scaled by its own power of two before the
/// residual is formed in the lane, so a residual entry far below the
/// region's maximum, which a region-wide scale would flush to zero in the
/// lane, is kept when its tile holds no large entry. Such a block can be
/// rejected where a region-wide scaling admitted it (at `tol = 0` in `f32`:
/// `A[0,0] = 2^100` and an off-diagonal pair `2^-60` against `0` in another
/// tile). The kept residual is the exact one the half-residual rule asks
/// for, but whether an entry is flushed depends on its tile.
///
/// This is the one-member case of [`admit_regions`], which
/// [`cuda_hermitian_regions_batched`] runs too; see there for the launch,
/// its transfers and its working set.
///
/// Only per-tile scalars are downloaded; no region is copied to the host.
#[doc(hidden)]
pub fn cuda_hermitian_regions<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    regions: &[(usize, usize)],
    relative_tolerance: f64,
) -> Result<Vec<bool>, DenseError> {
    let members = Members::One;
    ensure_cuda_device(ctx.device, members.op(), &[("src", src.device)])?;
    admit_regions::<D>(ctx, src, regions, members, relative_tolerance)
}
/// [`cuda_hermitian_regions`] over `members` stacked copies of the same
/// regions, member `b` of region `(offset, n)` at `offset + b *
/// member_stride`. Returns one decision per (member, region), member-major:
/// `decisions[b * regions.len() + r]`. Zero members is an empty stack: no
/// decisions, no transfers.
/// The caller must supply a finite, non-negative `relative_tolerance`.
///
/// Each (member, region) pair is decided by exactly the rule of
/// [`cuda_hermitian_regions`] — the same [`admit_regions`] launch — with its
/// own power-of-two normalizers: members of one batch may differ by many
/// orders of magnitude, and a normalizer shared across members would change
/// the acceptance of the small ones.
///
/// A complex stack of more than one member returns [`DenseError::Unsupported`]
/// before any device work. Why not admit it: the batched Hermitian solver it
/// feeds falls back inside Tenferro to one solver launch per member when
/// cuSOLVER lacks `XsyevBatched` (older than 11.7.1), and Tenferro offers no
/// public way to require or detect the batched routine, so a complex batch
/// could not keep its one-launch contract. Real stacks keep that fallback.
#[doc(hidden)]
pub fn cuda_hermitian_regions_batched<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    regions: &[(usize, usize)],
    members: usize,
    member_stride: usize,
    relative_tolerance: f64,
) -> Result<Vec<bool>, DenseError> {
    let members = Members::Stack {
        count: members,
        stride: member_stride,
    };
    ensure_cuda_device(ctx.device, members.op(), &[("src", src.device)])?;
    if D::IS_COMPLEX && members.count() > 1 {
        return Err(DenseError::Unsupported {
            op: members.op(),
            message: "a complex stack of more than one member: Tenferro exposes no way to \
                      require the batched Hermitian solver"
                .into(),
        });
    }
    if members.count() == 0 {
        // An empty stack has no (member, region) pair to decide, as an empty
        // `regions` list has none: the empty result, with no device work.
        return Ok(Vec::new());
    }
    admit_regions::<D>(ctx, src, regions, members, relative_tolerance)
}
/// How the admitted regions are stored: one copy each, or `count` copies
/// `stride` elements apart.
#[derive(Clone, Copy)]
enum Members {
    One,
    Stack { count: usize, stride: usize },
}
impl Members {
    fn op(self) -> &'static str {
        match self {
            Members::One => "cuda_hermitian",
            Members::Stack { .. } => "cuda_hermitian_batched",
        }
    }
    fn count(self) -> usize {
        match self {
            Members::One => 1,
            Members::Stack { count, .. } => count,
        }
    }
    fn stride(self) -> usize {
        match self {
            Members::One => 0,
            Members::Stack { stride, .. } => stride,
        }
    }
    /// The `n x n` column-major region at `offset`, every member of it, lies
    /// inside `src`.
    ///
    /// Why two validators rather than a one-member stack: each entry keeps
    /// the bound checks, and so the error variants, it had when it gathered
    /// each region through a strided view (`check_matrix_bound` for a single
    /// region, `CudaRegion` + `validate_region` for a stack).
    fn validate(self, src: &CudaDenseStorage, n: usize, offset: usize) -> Result<(), DenseError> {
        match self {
            Members::One => src.check_matrix_bound([n, n], [1, n], offset),
            Members::Stack { count, stride } => {
                let region = CudaRegion::new(vec![n, n, count], vec![1, n, stride], offset)?;
                validate_region(&region, src.len)?;
                isize_strides(region.strides())?;
                region.offset_isize().map(drop)
            }
        }
    }
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `hermitian.cu` (three addresses as `u64`).
#[repr(C)]
#[derive(Clone, Copy)]
struct HermitianArgs {
    src: u64,
    table: u64,
    results: u64,
}

/// The admission of both entries: one decision per (member, region),
/// member-major.
///
/// Every region of every member is validated on the host, in region order,
/// before any device work, so a rejected call touches nothing. One job per
/// (member, region) with `n > 0` goes into one table
/// (`HermitianTable`); one launch of the admission kernel reduces every
/// job, tile by tile (`TILE` = 1024 elements per CTA), to
/// the tile's maximum, sums of squares, residual maximum and their exact
/// power-of-two normalizers; the host rescales the tiles of each job to the
/// job's own normalizers and applies the rule (`input_stage`,
/// `residual_stage`, `scaled_hermitian_residual_accepts`).
///
/// Transfers, whatever the region or member count: one table upload
/// (`8·(5 + 3J)` bytes for `J` jobs), one zeroed results buffer
/// (`6` `f64` per tile), one download of it; no transfer when no region is
/// non-empty. Device working set: the table and the results, no copy of
/// the payload.
///
/// Reference: the rule is MatrixAlgebraKit 0.6.12
/// `src/implementations/eigh.jl:check_hermitian` ->
/// `src/common/matrixproperties.jl:ishermitian_approx` (its CUDA extension's
/// `norm(project_antihermitian(A)) <= max(atol, rtol·norm(A))`), reached per
/// block from TensorKit 0.17.1 `src/factorizations/matrixalgebrakit.jl`
/// (`eigh_full!` over `foreachblock`). symtn keeps its approved relative
/// tolerance instead of MAK's absolute `default_hermitian_tol`. QSpace
/// `d2d3d7d` `Source/wbarray_blas.cc:wbEigenS` ->
/// `Source/wbarray.hh:isHConj` -> `Source/wbarray.cc:wbarray::isSym_aux`
/// checks entrywise on the CPU and is not ported.
/// Neither reference has a device, cross-block or member-stacked admission
/// path: the tiles, normalizers and member axis are symtn's.
#[allow(unsafe_code)]
fn admit_regions<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    regions: &[(usize, usize)],
    members: Members,
    relative_tolerance: f64,
) -> Result<Vec<bool>, DenseError> {
    let op = members.op();
    let mut checked_dtype = false;
    for &(offset, n) in regions {
        if n == 0 {
            continue;
        }
        members.validate(src, n, offset)?;
        // After the first region's bounds, as the gathered view checked it.
        if !checked_dtype {
            ensure_payload_dtype::<D>(op, src)?;
            checked_dtype = true;
        }
    }
    let mut table = HermitianTable::build(regions, members.count(), members.stride())?;
    let slot_count = regions.len() * members.count();
    if table.jobs.is_empty() {
        return Ok(vec![true; slot_count]);
    }
    let tiles = table.tiles;
    let words = std::mem::take(&mut table.words);
    let len = words.len();
    let host = Tensor::from_vec_col_major(vec![len], words).map_err(|err| cuda_error(op, err))?;
    let table_tensor = upload_tensor(&ctx.runtime, &host).map_err(|err| cuda_error(op, err))?;
    record_h2d(len * std::mem::size_of::<i64>());
    let result_words = tiles as usize * TILE_WORDS;
    let results = CudaDenseStorage::zeros::<f64>(ctx, result_words)?;
    let capability = capability(ctx);
    let error = |message: String| raw_session::runtime_error(op, message);
    in_session(ctx, op, |session| {
        let module = session.resource(|| KernelModule::<HermitianKernel>::load(capability))?;
        let source = D::typed(&src.tensor).ok_or_else(|| error("payload dtype".into()))?;
        let table_typed = table_tensor
            .as_typed::<i64>()
            .ok_or_else(|| error("the admission table is not i64".into()))?;
        let results_typed =
            f64::typed(&results.tensor).ok_or_else(|| error("the results are not f64".into()))?;
        let mut args = HermitianArgs {
            src: session.tensor(source)?.raw_ptr() as u64,
            table: session.tensor(table_typed)?.raw_ptr() as u64,
            results: session.tensor_mut(results_typed)?.raw_ptr() as u64,
        };
        let mut params = [(&mut args as *mut HermitianArgs).cast::<c_void>()];
        // SAFETY: the function is entry `D::OPERAND_SLOT` of this engine's
        // admission module (the resource store is per engine, and the raw
        // scope makes its context current); `params` holds one pointer to a
        // `HermitianArgs`, the layout of that entry's `Args<T>`, alive for
        // this call. Every address is a registered allocation of this
        // runtime (`Session::tensor`/`tensor_mut`), the results a fresh one.
        // CTA `t` reads the table's header, job and prefix words (the table
        // was built with `tiles` CTAs' worth of prefix), then only its job's
        // region of `src` for every member, which `Members::validate`
        // proved inside `src` above; it writes only its own `TILE_WORDS`
        // words of the results, `tiles · TILE_WORDS` long, so no element is
        // written twice. Every barrier is reached by all threads of the CTA
        // (the kernel's branches around a barrier depend only on CTA-uniform
        // values). The stream is the session's own, so every operand
        // outlives the work (tenferro frees in stream order).
        unsafe {
            nvrtc_module::launch(
                op,
                module.function(D::OPERAND_SLOT),
                (tiles, 1, 1),
                0,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    })?;
    let words = download_scalars::<f64>(ctx, &results.tensor)?;
    if words.len() < result_words {
        return Err(cuda_error(
            op,
            format!(
                "the admission returned {} words; expected {result_words}",
                words.len()
            ),
        ));
    }
    let max_exp = <D::Real as CudaRealScalar>::MAX_EXP;
    Ok(table.decide(&words, slot_count, max_exp, relative_tolerance))
}
