//! The device column gauge ([`crate::FactorGauge::LargestInLeft`]) as one
//! NVRTC launch on the caller's CUDA engine, on tenferro's own stream through
//! the public raw session. Its only `unsafe` is the launch call, documented
//! with the invariant that makes it sound.
//!
//! Why a symtn kernel and not a Tenferro op composition: Tenferro has no
//! arg-max reduction, so "the first largest entry" composed from its ops took
//! 13 submissions per factor, a row-weight upload per call, and compared by
//! `abs` with NaN poisoning a whole column, where the Host compares by
//! `norm_sqr` and skips NaN. The kernel is one submission per factor and
//! reproduces the Host's bits.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;

const OP: &str = "cuda_column_gauge";

/// The gauge kernel's source; its entries are indexed by
/// [`CudaScalar::OPERAND_SLOT`].
pub(super) struct GaugeKernel;

impl KernelSource for GaugeKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_factor_gauge.cu";
    const SOURCE: &'static str = concat!(
        include_str!("factor_common.cuh"),
        include_str!("factor_gauge.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_gauge_f32",
        "symtn_gauge_f64",
        "symtn_gauge_c32",
        "symtn_gauge_c64",
    ];
}

fn runtime_error(message: String) -> tenferro_tensor::Error {
    raw_session::runtime_error(OP, message)
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `factor_gauge.cu` (two pointers as `u64`, then six `i64`).
#[repr(C)]
#[derive(Clone, Copy)]
struct GaugeArgs {
    left: u64,
    right: u64,
    rows: i64,
    k: i64,
    left_member_stride: i64,
    cols: i64,
    right_rows: i64,
    right_member_stride: i64,
}

/// The Host [`crate::FactorGauge::LargestInLeft`] of a compact column-major
/// left factor, in place on the device: for every column, the first entry of
/// largest `norm_sqr` (computed in `f64`, NaN entries never chosen) is made
/// real and non-negative by `left[:, j] *= conj(phase)`, and row `j` of
/// `right` is scaled by `phase`, so `left · diag(s) · right` is unchanged. A
/// zero column, or one whose pivot already is real non-negative, keeps its
/// bits. The results are the Host gauge's bits for the same raw factors:
/// MatrixAlgebraKit's `gaugefix!(svd_compact!)` / `gaugefix!(eigh_full!)`
/// with the Host's tie rule (first row in column order), which a reduction
/// tree alone does not fix.
///
/// `left` is `[rows, columns, members..]`: every axis after the second indexes
/// a member, so a stacked `[n, n, members]` eigenvector buffer is one launch.
/// `right`, when present, is `[right_rows, cols, members..]` with the same
/// member axes (an SVD's `Vh`). Only the first `min(columns, right_rows)`
/// columns, each with its row, are gauged: a full SVD's other vectors have no
/// partner. Members are compact, one after the other.
///
/// Cost: one kernel launch (one `gauge_ops`), no transfer and no allocation;
/// nothing when an extent of `left` is zero. Each element of `left` is read
/// twice and written at most once, each of `right` read and written at most
/// once.
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`], [`DenseError::ShapeMismatch`] for a `left`
/// below rank two, a `right` that does not match it or a factor whose
/// strides are not compact column-major, and
/// [`DenseError::Backend`] for a foreign buffer, more than `2^31 - 1` columns
/// in all, or a failed compile, load or launch. A rejected call writes
/// nothing.
#[allow(unsafe_code)]
pub fn cuda_column_gauge<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    left: &mut CudaDenseStorage,
    right: Option<&mut CudaDenseStorage>,
) -> Result<(), DenseError> {
    ensure_payload_dtype::<D>(OP, left)?;
    ctx.ensure_owns(OP, &[&*left])?;
    let shape = left.tensor.shape();
    let &[rows, columns, ref members @ ..] = shape else {
        return Err(DenseError::ShapeMismatch {
            op: OP,
            expected: vec![2],
            actual: vec![shape.len()],
        });
    };
    let members: usize = members.iter().product();
    let (right_rows, cols) = match right.as_deref() {
        None => (columns, 0),
        Some(right) => {
            ensure_payload_dtype::<D>(OP, right)?;
            ctx.ensure_owns(OP, &[right])?;
            let right_shape = right.tensor.shape();
            match right_shape {
                &[right_rows, cols, ref members @ ..] if members == &shape[2..] => {
                    (right_rows, cols)
                }
                _ => {
                    let own = right_shape.iter().take(2);
                    return Err(DenseError::ShapeMismatch {
                        op: OP,
                        expected: own.chain(&shape[2..]).copied().collect(),
                        actual: right_shape.to_vec(),
                    });
                }
            }
        }
    };
    let k = columns.min(right_rows);
    if rows == 0 || k == 0 || members == 0 {
        return Ok(());
    }
    // The kernel addresses element `i` of a factor at `i` elements past its
    // allocation's start (`Session::tensor_mut` yields that start).
    ensure_compact::<D>(left)?;
    right.as_deref().map(ensure_compact::<D>).transpose()?;
    let grid = k
        .checked_mul(members)
        .and_then(|columns| u32::try_from(columns).ok())
        .filter(|&columns| columns <= i32::MAX as u32)
        .ok_or_else(|| cuda_error(OP, "more than 2^31 - 1 gauged columns in one launch"))?;
    let word = |value: usize| i64::try_from(value).map_err(|_| DenseError::OutOfBounds);
    let geometry = GaugeArgs {
        left: 0,
        right: 0,
        rows: word(rows)?,
        k: word(k)?,
        left_member_stride: word(rows * columns)?,
        cols: word(cols)?,
        right_rows: word(right_rows)?,
        right_member_stride: word(right_rows * cols)?,
    };
    let capability = capability(ctx);
    let (left, right) = (&*left, right.as_deref());
    fn typed<D: CudaScalar>(storage: &CudaDenseStorage) -> TfResult<&TypedTensor<D>> {
        D::typed(&storage.tensor).ok_or_else(|| runtime_error("payload dtype".into()))
    }
    in_session(ctx, OP, |session| {
        let module = session.resource(|| KernelModule::<GaugeKernel>::load(capability))?;
        let address = |storage: &CudaDenseStorage| -> TfResult<u64> {
            let view = session.tensor_mut(typed::<D>(storage)?)?;
            if view.byte_len() < storage.len() * std::mem::size_of::<D>() {
                return Err(runtime_error(
                    "a factor's allocation is shorter than its shape".into(),
                ));
            }
            Ok(view.raw_ptr() as u64)
        };
        let mut args = GaugeArgs {
            left: address(left)?,
            right: right.map(address).transpose()?.unwrap_or(0),
            ..geometry
        };
        if args.right == args.left {
            return Err(runtime_error("the two factors share one allocation".into()));
        }
        let mut params = [(&mut args as *mut GaugeArgs).cast::<c_void>()];
        // SAFETY: the function is entry `D::OPERAND_SLOT` of this engine's
        // gauge module (the resource store is per engine, and the raw scope
        // makes its context current); `params` holds one pointer to a
        // `GaugeArgs`, the layout of that entry's `Args<T>`, alive for this
        // call. Both addresses are registered allocations of this runtime
        // (`Session::tensor_mut`) of at least their shape's elements, checked
        // above, and distinct; `right` is null when absent and the kernel then
        // never touches it. CTA `j + k * b` reads and writes only column `j`
        // of member `b` of `left` (`rows` elements at `b * rows * columns + j
        // * rows`) and row `j` of member `b` of `right` (`cols` elements at
        // stride `right_rows`), all inside the shapes, since `k` exceeds
        // neither `columns` nor `right_rows`; distinct CTAs touch disjoint
        // elements, and within a CTA every element is one thread's, written
        // only after the barrier that ends every read of the column. The
        // stream is the session's own, so both factors outlive the work
        // (tenferro frees in stream order).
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
    })?;
    record(|stats| stats.gauge_ops += 1);
    Ok(())
}

/// Refuses a factor whose strides are not compact column-major. An owned
/// Tenferro tensor has no element offset (`TypedTensor` exposes none), so
/// compact strides put element `i` at `i` elements past the allocation base.
fn ensure_compact<D: CudaScalar>(storage: &CudaDenseStorage) -> Result<(), DenseError> {
    let tensor =
        D::typed(&storage.tensor).ok_or_else(|| dtype_mismatch::<D>(OP, &storage.tensor))?;
    compact_col_major(tensor.shape(), tensor.strides())
}

fn compact_col_major(shape: &[usize], strides: &[isize]) -> Result<(), DenseError> {
    let mut step = 1usize;
    let compact = shape.len() == strides.len()
        && shape.iter().zip(strides).all(|(&dim, &stride)| {
            let matches = usize::try_from(stride) == Ok(step);
            step = step.saturating_mul(dim);
            matches
        });
    if compact {
        return Ok(());
    }
    let mut step = 1usize;
    Err(DenseError::ShapeMismatch {
        op: OP,
        expected: shape
            .iter()
            .map(|&dim| {
                let stride = step;
                step = step.saturating_mul(dim);
                stride
            })
            .collect(),
        actual: strides.iter().map(|&stride| stride as usize).collect(),
    })
}

#[cfg(test)]
mod tests;
