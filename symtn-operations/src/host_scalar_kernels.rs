use core::ops::{Add, Mul};

use num_traits::{One, Zero};

use strided_kernel::{
    axpy_conj_raw, axpy_raw, copy_scale_conj_raw, copy_scale_raw, CopyPlan, RawStridedMut,
    RawStridedRef, RAW_FUSED_RANK_LIMIT,
};

use smallvec::SmallVec;

use crate::kernel_adapter::movement::{span, with_conjugation, Accumulate, Axpby, Init, Write};
use crate::kernel_adapter::{
    fuse_layout_in_order, normalize_fused_layout, BakedFusedLayout, FusedLayoutScratch,
    FUSED_LAYOUT_INLINE_RANK,
};
use crate::scalar::scale_value;
use crate::strided::error as strided_error;
use crate::{ConjugateValue, DenseBlockScalar, OperationError};

/// Host scalar strided kernel boundary.
///
/// This module owns the current host-slice scalar kernels used by tensoradd,
/// pack, scatter, and scale replay. Higher-level tree/fusion algorithms should
/// call these primitives instead of embedding raw strided loops directly.
#[allow(clippy::too_many_arguments)]
pub fn tensoradd_raw_strided_kernel<T>(
    exec: crate::host_pool::Exec<'_>,
    zero_strides: &mut Vec<isize>,
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    alpha: T,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    validate_raw_strided_views(
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
    )?;
    tensoradd_raw_strided_kernel_trusted(
        exec,
        zero_strides,
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        source_conjugate,
        alpha,
        beta,
    )
}

/// [`tensoradd_raw_strided_kernel`] over raw strided views the caller has
/// already proved in bounds; only debug builds re-check them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tensoradd_raw_strided_kernel_trusted<T>(
    exec: crate::host_pool::Exec<'_>,
    zero_strides: &mut Vec<isize>,
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    alpha: T,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    zero_strides.clear();
    #[cfg(debug_assertions)]
    validate_raw_strided_views(
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
    )?;
    raw_strided_combine_loop(
        exec,
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        source_conjugate,
        raw_strided_action(alpha, beta),
    )
}

/// Conjugated dot product over one strided block, accumulated in `T` along
/// each axis in turn, every axis by [`blocked_sum`]: the rounding error grows
/// with `Σ_axis (SUM_BLOCK + extent / SUM_BLOCK)`, not with the block's element
/// count. A caller that adds several blocks adds one rounding per block.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn bilinear_raw_strided_kernel_mapped<T, L, R>(
    lhs_data: &[T],
    rhs_data: &[T],
    shape: &[usize],
    lhs_stride: L,
    rhs_stride: R,
    lhs_offset: isize,
    rhs_offset: isize,
    lhs_conjugate: bool,
    rhs_conjugate: bool,
) -> Result<T, OperationError>
where
    T: DenseBlockScalar,
    L: Copy + Fn(usize) -> Result<isize, OperationError>,
    R: Copy + Fn(usize) -> Result<isize, OperationError>,
{
    validate_raw_strided_bounds_mapped(lhs_data.len(), shape, lhs_stride, lhs_offset)?;
    validate_raw_strided_bounds_mapped(rhs_data.len(), shape, rhs_stride, rhs_offset)?;
    let len = crate::strided::element_count(shape)?;
    if len == 0 {
        return Ok(T::zero());
    }
    if shape.is_empty() {
        return Ok(
            lhs_data[checked_offset_to_index(lhs_offset)?].maybe_conj(lhs_conjugate)
                * rhs_data[checked_offset_to_index(rhs_offset)?].maybe_conj(rhs_conjugate),
        );
    }
    bilinear_raw_strided_recurse_mapped(
        shape.len() - 1,
        lhs_data,
        rhs_data,
        shape,
        lhs_stride,
        rhs_stride,
        lhs_offset,
        rhs_offset,
        lhs_conjugate,
        rhs_conjugate,
    )
}

fn validate_raw_strided_bounds_mapped<F>(
    len: usize,
    shape: &[usize],
    stride: F,
    offset: isize,
) -> Result<(), OperationError>
where
    F: Fn(usize) -> Result<isize, OperationError>,
{
    if shape.contains(&0) {
        return Ok(());
    }
    let (min_offset, max_offset) = strided_extrema((offset, offset), shape, stride)?;
    validate_reachable_bounds(len, min_offset, max_offset)
}

/// Extends `(min, max)` by the lowest and highest offset a strided traversal
/// of `shape` reaches. An axis of extent 0 or 1 moves nothing and its stride
/// is not read; whether an empty view touches memory at all is the caller's
/// question.
pub(crate) fn strided_extrema<F>(
    (mut min_offset, mut max_offset): (isize, isize),
    shape: &[usize],
    stride: F,
) -> Result<(isize, isize), OperationError>
where
    F: Fn(usize) -> Result<isize, OperationError>,
{
    for (axis, &dim) in shape.iter().enumerate() {
        if dim <= 1 {
            continue;
        }
        let dim = isize::try_from(dim - 1).map_err(|_| OperationError::ElementCountOverflow)?;
        let end = stride(axis)?
            .checked_mul(dim)
            .ok_or(OperationError::ElementCountOverflow)?;
        if end >= 0 {
            max_offset = max_offset
                .checked_add(end)
                .ok_or(OperationError::ElementCountOverflow)?;
        } else {
            min_offset = min_offset
                .checked_add(end)
                .ok_or(OperationError::ElementCountOverflow)?;
        }
    }
    Ok((min_offset, max_offset))
}

/// Source bound of a strided trace of a nonempty output: every output
/// position lies at or above offset 0 and, when the trace is nonempty, every
/// output position plus every trace position lies below `src_len`.
///
/// Why check the output side of an empty trace: the trace writers still form
/// the per-output source base with unchecked arithmetic.
pub(crate) fn validate_trace_source_bounds(
    src_len: usize,
    src_offset: isize,
    output_shape: &[usize],
    src_output_strides: &[isize],
    trace_shape: &[usize],
    src_trace_strides: &[isize],
) -> Result<(), OperationError> {
    let (src_min, src_max) = strided_extrema((src_offset, src_offset), output_shape, |axis| {
        Ok(src_output_strides[axis])
    })?;
    if src_min < 0 {
        return Err(OperationError::OffsetOverflow { value: usize::MAX });
    }
    if trace_shape.contains(&0) {
        return Ok(());
    }
    let (src_min, src_max) = strided_extrema((src_min, src_max), trace_shape, |axis| {
        Ok(src_trace_strides[axis])
    })?;
    validate_reachable_bounds(src_len, src_min, src_max)
}

#[allow(clippy::too_many_arguments)]
fn bilinear_raw_strided_recurse_mapped<T, L, R>(
    axis: usize,
    lhs_data: &[T],
    rhs_data: &[T],
    shape: &[usize],
    lhs_stride: L,
    rhs_stride: R,
    lhs_base: isize,
    rhs_base: isize,
    lhs_conjugate: bool,
    rhs_conjugate: bool,
) -> Result<T, OperationError>
where
    T: DenseBlockScalar,
    L: Copy + Fn(usize) -> Result<isize, OperationError>,
    R: Copy + Fn(usize) -> Result<isize, OperationError>,
{
    let lhs_axis_stride = lhs_stride(axis)?;
    let rhs_axis_stride = rhs_stride(axis)?;
    blocked_sum(shape[axis], |index| {
        let lhs = checked_strided_offset(lhs_base, index, lhs_axis_stride)?;
        let rhs = checked_strided_offset(rhs_base, index, rhs_axis_stride)?;
        if axis == 0 {
            return Ok(
                lhs_data[checked_offset_to_index(lhs)?].maybe_conj(lhs_conjugate)
                    * rhs_data[checked_offset_to_index(rhs)?].maybe_conj(rhs_conjugate),
            );
        }
        bilinear_raw_strided_recurse_mapped(
            axis - 1,
            lhs_data,
            rhs_data,
            shape,
            lhs_stride,
            rhs_stride,
            lhs,
            rhs,
            lhs_conjugate,
            rhs_conjugate,
        )
    })
}

/// Terms of one block of a [`blocked_sum`].
const SUM_BLOCK: usize = 1024;

/// `Σ_{i < len} term(i)` in `T`: blocks of [`SUM_BLOCK`] terms summed in
/// order, the block sums added in order. Why blocks: one running `f32` sum
/// gains a rounding error proportional to `len`.
#[inline]
fn blocked_sum<T: Zero>(
    len: usize,
    mut term: impl FnMut(usize) -> Result<T, OperationError>,
) -> Result<T, OperationError> {
    let mut total = T::zero();
    for start in (0..len).step_by(SUM_BLOCK) {
        let mut block = T::zero();
        for index in start..len.min(start + SUM_BLOCK) {
            block = block + term(index)?;
        }
        total = total + block;
    }
    Ok(total)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RawStridedAction<T> {
    /// `alpha == 1, beta == 0`: bit-exact copy (or conjugate). Why not
    /// `CopyScale { alpha: 1 }`: `1 * (inf + 0i)` is `inf + NaN i` for complex
    /// scalars, so a plain copy must not multiply (TensorKit skips the scale
    /// for `One()` as well).
    Copy,
    CopyScale {
        alpha: T,
    },
    Axpy {
        alpha: T,
    },
    Axpby {
        alpha: T,
        beta: T,
    },
}

pub(crate) fn raw_strided_action<T>(alpha: T, beta: T) -> RawStridedAction<T>
where
    T: Copy + PartialEq + Zero + One,
{
    if beta.is_zero() {
        if alpha.is_one() {
            RawStridedAction::Copy
        } else {
            RawStridedAction::CopyScale { alpha }
        }
    } else if beta.is_one() {
        RawStridedAction::Axpy { alpha }
    } else {
        RawStridedAction::Axpby { alpha, beta }
    }
}

/// `dst = alpha * src + beta * dst` over raw strided views the caller has
/// already proved in bounds; only debug builds re-check them.
///
/// # Panics
///
/// If a reachable offset lies outside `dst_data` or `src_data`, a release
/// build panics on bounds-checked slice indexing (possibly after partial
/// writes); it is never undefined behavior.
#[allow(clippy::too_many_arguments)]
pub fn axpby_raw_strided_kernel_trusted<T>(
    exec: crate::host_pool::Exec<'_>,
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    alpha: T,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    #[cfg(debug_assertions)]
    validate_raw_strided_views(
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
    )?;
    raw_strided_combine_loop(
        exec,
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        false,
        raw_strided_action(alpha, beta),
    )
}

/// `dst = beta * dst` over a raw strided view the caller has already proved
/// in bounds; only debug builds re-check it (returning an error before any
/// write).
///
/// # Panics
///
/// If a reachable offset lies outside `dst_data`, a release build either
/// returns [`OperationError::OffsetOverflow`] or panics on bounds-checked
/// slice indexing, in both cases possibly after partial writes; it is never
/// undefined behavior.
pub fn scale_raw_strided_kernel_trusted<T>(
    dst_data: &mut [T],
    shape: &[usize],
    dst_strides: &[isize],
    dst_offset: isize,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy + Mul<T, Output = T> + Zero,
{
    #[cfg(debug_assertions)]
    validate_raw_strided_bounds(dst_data.len(), shape, dst_strides, dst_offset)?;
    raw_strided_scale_loop(dst_data, shape, dst_strides, dst_offset, beta)
}

/// Executes a coefficient-weighted raw trace layout already admitted by a
/// tensor trace descriptor.
///
/// The caller must provide matching shape/stride ranks and ranges reachable
/// within `dst_data` and `src_data`. Empty traces require representable,
/// nonnegative source output bases but do not require those bases to index
/// `src_data`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn tensortrace_raw_strided_kernel_add_with_coefficient_trusted<T, C>(
    dst_data: &mut [T],
    src_data: &[T],
    output_shape: &[usize],
    trace_shape: &[usize],
    dst_strides: &[isize],
    src_output_strides: &[isize],
    src_trace_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    alpha: T,
    coefficient: C,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + crate::RecouplingCoefficientAction<C>,
    C: Copy,
{
    #[cfg(any(test, debug_assertions))]
    let (output_len, trace_len) = validate_tensortrace_raw_layout(
        dst_data.len(),
        src_data.len(),
        output_shape,
        trace_shape,
        dst_strides,
        src_output_strides,
        src_trace_strides,
        dst_offset,
        src_offset,
    )?;
    #[cfg(not(any(test, debug_assertions)))]
    let (output_len, trace_len) = (
        crate::strided::element_count(output_shape)?,
        crate::strided::element_count(trace_shape)?,
    );
    tensortrace_raw_strided_kernel_add_with_coefficient_loop(
        dst_data,
        src_data,
        output_shape,
        trace_shape,
        dst_strides,
        src_output_strides,
        src_trace_strides,
        dst_offset,
        src_offset,
        source_conjugate,
        alpha,
        coefficient,
        output_len,
        trace_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn tensortrace_raw_strided_kernel_add_with_coefficient_loop<T, C>(
    dst_data: &mut [T],
    src_data: &[T],
    output_shape: &[usize],
    trace_shape: &[usize],
    dst_strides: &[isize],
    src_output_strides: &[isize],
    src_trace_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    alpha: T,
    coefficient: C,
    output_len: usize,
    trace_len: usize,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + crate::RecouplingCoefficientAction<C>,
    C: Copy,
{
    // TensorKit's `_trace_permute!` skips a zero coefficient and otherwise
    // folds `α′ = α * coeff`, keeping the coefficient in its own type; then
    // TensorOperations' `stridedtensortrace!` adds `scale(aᵢ, α′)` for every
    // traced element into `C` (`_mapreducedim!(Scaler(α′), Adder(), …)`).
    // Why not scale the traced sum once: `α′ * Σ aᵢ` overflows where
    // `Σ α′ aᵢ` does not, and `0 * inf` is NaN where `scale` gives zero.
    if T::coefficient_as_data(coefficient).is_zero() {
        return Ok(());
    }
    let scale = crate::TransformScale::new(alpha, coefficient);
    for output_linear in 0..output_len {
        let dst_index =
            strided_linear_offset(output_linear, output_shape, dst_strides, dst_offset)?;
        let src_base =
            strided_linear_offset(output_linear, output_shape, src_output_strides, src_offset)?;
        let src_base = isize::try_from(src_base)
            .map_err(|_| OperationError::OffsetOverflow { value: src_base })?;
        let mut accumulator = dst_data[dst_index];
        for trace_linear in 0..trace_len {
            let src_index =
                strided_linear_offset(trace_linear, trace_shape, src_trace_strides, src_base)?;
            accumulator =
                accumulator + scale.scale(src_data[src_index].maybe_conj(source_conjugate));
        }
        dst_data[dst_index] = accumulator;
    }
    Ok(())
}

// The trusted kernel's guard: checked in debug builds, and in this crate's
// unit tests whatever the profile, since they assert its errors.
#[cfg(any(test, debug_assertions))]
#[allow(clippy::too_many_arguments)]
fn validate_tensortrace_raw_layout(
    dst_len: usize,
    src_len: usize,
    output_shape: &[usize],
    trace_shape: &[usize],
    dst_strides: &[isize],
    src_output_strides: &[isize],
    src_trace_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
) -> Result<(usize, usize), OperationError> {
    validate_rank(output_shape, dst_strides)?;
    validate_rank(output_shape, src_output_strides)?;
    validate_rank(trace_shape, src_trace_strides)?;

    let output_len = crate::strided::element_count(output_shape)?;
    let trace_len = crate::strided::element_count(trace_shape)?;
    if output_len == 0 {
        return Ok((output_len, trace_len));
    }

    validate_raw_strided_bounds(dst_len, output_shape, dst_strides, dst_offset)?;
    validate_trace_source_bounds(
        src_len,
        src_offset,
        output_shape,
        src_output_strides,
        trace_shape,
        src_trace_strides,
    )?;
    Ok((output_len, trace_len))
}

fn validate_rank(shape: &[usize], strides: &[isize]) -> Result<(), OperationError> {
    if shape.len() != strides.len() {
        return Err(OperationError::RankMismatch {
            expected: shape.len(),
            actual: strides.len(),
        });
    }
    Ok(())
}

fn validate_reachable_bounds(
    len: usize,
    min_offset: isize,
    max_offset: isize,
) -> Result<(), OperationError> {
    if min_offset < 0 {
        return Err(OperationError::OffsetOverflow { value: usize::MAX });
    }
    let max_offset = checked_offset_to_index(max_offset)?;
    if max_offset >= len {
        return Err(OperationError::OffsetOverflow { value: max_offset });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_raw_strided_views<T>(
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
) -> Result<(), OperationError> {
    validate_raw_strided_bounds(dst_data.len(), shape, dst_strides, dst_offset)?;
    validate_raw_strided_bounds(src_data.len(), shape, src_strides, src_offset)?;
    Ok(())
}

#[doc(hidden)]
pub fn validate_raw_strided_bounds(
    len: usize,
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Result<(), OperationError> {
    validate_rank(shape, strides)?;
    validate_raw_strided_bounds_mapped(len, shape, |axis| Ok(strides[axis]), offset)
}

fn raw_strided_scale_loop<T>(
    dst_data: &mut [T],
    shape: &[usize],
    dst_strides: &[isize],
    dst_offset: isize,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy + Mul<T, Output = T> + Zero,
{
    let len = crate::strided::element_count(shape)?;
    if len == 0 {
        return Ok(());
    }
    if shape.is_empty() {
        let dst_index = checked_offset_to_index(dst_offset)?;
        dst_data[dst_index] = scale_value(dst_data[dst_index], beta);
        return Ok(());
    }
    if is_column_major_contiguous(shape, dst_strides)? {
        let dst_start = checked_offset_to_index(dst_offset)?;
        let dst_end = dst_start
            .checked_add(len)
            .ok_or_else(|| OperationError::ElementCountOverflow)?;
        let dst = dst_data
            .get_mut(dst_start..dst_end)
            .ok_or_else(|| OperationError::OffsetOverflow { value: dst_end })?;
        if beta.is_zero() {
            dst.fill(T::zero() * beta);
        } else {
            dst.iter_mut().for_each(|value| *value = beta * *value);
        }
        return Ok(());
    }

    raw_strided_scale_recurse(
        shape.len() - 1,
        dst_data,
        shape,
        dst_strides,
        dst_offset,
        beta,
    )
}

fn raw_strided_scale_recurse<T>(
    axis: usize,
    dst_data: &mut [T],
    shape: &[usize],
    dst_strides: &[isize],
    dst_base: isize,
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy + Mul<T, Output = T> + Zero,
{
    if axis == 0 {
        for index in 0..shape[0] {
            let dst_index =
                checked_offset_to_index(checked_strided_offset(dst_base, index, dst_strides[0])?)?;
            dst_data[dst_index] = scale_value(dst_data[dst_index], beta);
        }
        return Ok(());
    }

    for index in 0..shape[axis] {
        raw_strided_scale_recurse(
            axis - 1,
            dst_data,
            shape,
            dst_strides,
            checked_strided_offset(dst_base, index, dst_strides[axis])?,
            beta,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn raw_strided_combine_loop<T>(
    mut exec: crate::host_pool::Exec<'_>,
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    action: RawStridedAction<T>,
) -> Result<(), OperationError>
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue + Send + Sync,
{
    if crate::strided::element_count(shape)? == 0 {
        return Ok(());
    }
    combine_fused_layout(
        exec.reborrow(),
        dst_data,
        src_data,
        shape,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        source_conjugate,
        action,
        &mut FusedLayoutScratch::default(),
        &mut SmallVec::new(),
    )
}

/// The one combine entry of the raw loop and the checked adapter.
///
/// A destination whose axes are not separated (see
/// [`destination_axes_separated`]) is fused in its axis order with
/// [`fuse_layout_in_order`] and walked by one span walk, in the column-major
/// order of `shape`. Otherwise a raw rank within [`RAW_FUSED_RANK_LIMIT`] is
/// first offered to Strided's raw kernels on the raw layout, which Strided
/// fuses itself. What remains is normalized with [`normalize_fused_layout`]
/// (unit axes dropped, axes ordered by destination stride, axes contiguous
/// in both operands merged) and chooses the kernel by the fused rank: up to
/// [`RAW_FUSED_RANK_LIMIT`] Strided's raw kernels, otherwise one span walk
/// over the fused axes.
///
/// Strided gates on the rank it is given, before dropping unit axes, so a
/// raw rank above its limit must be fused here first. A raw rank within the
/// limit was already offered, and fusion changes neither the action nor
/// destination separation, so it is not offered again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_fused_layout<T>(
    mut exec: crate::host_pool::Exec<'_>,
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    raw_dst_strides: &[isize],
    raw_src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    action: RawStridedAction<T>,
    layout: &mut FusedLayoutScratch,
    index: &mut SmallVec<[usize; FUSED_LAYOUT_INLINE_RANK]>,
) -> Result<(), OperationError>
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue + Send + Sync,
{
    // Why not normalize every layout: normalization orders axes by
    // destination stride, and on a destination whose axes are not separated
    // (possibly aliasing) that reorder would change the overwrite winner and
    // the accumulation order of the column-major order of `shape`. Fused in
    // order instead, the layout keeps that order, which `span` walks
    // (repeated slots updated in source order).
    if !destination_axes_separated(shape, raw_dst_strides) {
        fuse_layout_in_order(shape, raw_dst_strides, raw_src_strides, layout)?;
        walk_fused_layout(
            action,
            source_conjugate,
            dst_data,
            src_data,
            layout,
            dst_offset,
            src_offset,
            index,
        );
        return Ok(());
    }
    if shape.len() <= RAW_FUSED_RANK_LIMIT
        && strided_raw_action(
            dst_data,
            src_data,
            shape,
            raw_dst_strides,
            raw_src_strides,
            dst_offset,
            src_offset,
            source_conjugate,
            action,
            exec.reborrow(),
        )?
    {
        return Ok(());
    }
    normalize_fused_layout(shape, raw_dst_strides, raw_src_strides, layout)?;
    let (dims, dst_strides, src_strides) =
        (layout.dims(), layout.dst_strides(), layout.src_strides());
    if shape.len() > RAW_FUSED_RANK_LIMIT
        && strided_raw_action(
            dst_data,
            src_data,
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            source_conjugate,
            action,
            exec,
        )?
    {
        return Ok(());
    }
    walk_fused_layout(
        action,
        source_conjugate,
        dst_data,
        src_data,
        layout,
        dst_offset,
        src_offset,
        index,
    );
    Ok(())
}

/// [`raw_action_span`] over the layout `combine_fused_layout` fused into
/// `layout`, with `index` sized to its rank.
#[allow(clippy::too_many_arguments)]
fn walk_fused_layout<T>(
    action: RawStridedAction<T>,
    conjugate: bool,
    dst_data: &mut [T],
    src_data: &[T],
    layout: &FusedLayoutScratch,
    dst_offset: isize,
    src_offset: isize,
    index: &mut SmallVec<[usize; FUSED_LAYOUT_INLINE_RANK]>,
) where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue,
{
    let (dims, dst_strides, src_strides) =
        (layout.dims(), layout.dst_strides(), layout.src_strides());
    index.clear();
    index.resize(dims.len(), 0);
    raw_action_span(
        action,
        conjugate,
        dst_data,
        src_data,
        BakedFusedLayout::from_compiled_normalized_slices(dims, dst_strides, src_strides),
        dst_offset,
        src_offset,
        index,
    );
}

/// `action` on `op(src)` (conjugation when `conjugate`) over one normalized
/// layout, on the span leaf, with the scalar kernels' arithmetic: a bit-exact
/// copy for [`RawStridedAction::Copy`], [`scale_value`] otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_action_span<T>(
    action: RawStridedAction<T>,
    conjugate: bool,
    dst_data: &mut [T],
    src_data: &[T],
    layout: BakedFusedLayout<'_>,
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
) where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue,
{
    let (dst, src) = (dst_data, src_data);
    let scaled = move |alpha: T| move |value: T| scale_value(value.maybe_conj(conjugate), alpha);
    match action {
        RawStridedAction::Copy => with_conjugation!(T, conjugate, |map| span::<Init, _, T>(
            dst,
            src,
            layout,
            dst_offset,
            src_offset,
            index,
            &Write(map),
        )),
        RawStridedAction::CopyScale { alpha } => span::<Init, _, T>(
            dst,
            src,
            layout,
            dst_offset,
            src_offset,
            index,
            &Write(scaled(alpha)),
        ),
        RawStridedAction::Axpy { alpha } => span::<Init, _, T>(
            dst,
            src,
            layout,
            dst_offset,
            src_offset,
            index,
            &Accumulate(scaled(alpha)),
        ),
        RawStridedAction::Axpby { alpha, beta } => span::<Init, _, T>(
            dst,
            src,
            layout,
            dst_offset,
            src_offset,
            index,
            &Axpby {
                beta,
                map: scaled(alpha),
            },
        ),
    }
}

/// Runs `Copy`, a nonzero `CopyScale` and a nonzero `Axpy` through Strided's
/// raw kernels, which compute the same per-element expression as
/// [`raw_action_span`]. Returns `Ok(false)`, without touching `dst`,
/// when the call must stay on symtn's loop:
///
/// - `Axpby` (Strided has no allocation-free axpby) and a zero `alpha`, whose
///   TensorKit zero rule Strided's `alpha * x` would break (`0 * inf = NaN`);
/// - rank above [`RAW_FUSED_RANK_LIMIT`], where Strided falls back to
///   allocating view kernels. Strided gates on the rank it is given, before
///   dropping unit axes, so [`combine_fused_layout`] passes the fused layout
///   of a larger raw rank.
///
/// The caller proves that the destination axes are separated (see
/// [`destination_axes_separated`]), as [`combine_fused_layout`] does once
/// for both of its offers. Strided replays axes in destination stride
/// order, so on an aliasing destination the overwrite winner and the
/// accumulation order would differ from the column-major order of the
/// shape that [`combine_fused_layout`] keeps for such layouts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strided_raw_action<T>(
    dst_data: &mut [T],
    src_data: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    source_conjugate: bool,
    action: RawStridedAction<T>,
    exec: crate::host_pool::Exec<'_>,
) -> Result<bool, OperationError>
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue + Send + Sync,
{
    match action {
        RawStridedAction::Copy => {}
        RawStridedAction::CopyScale { alpha } | RawStridedAction::Axpy { alpha }
            if !alpha.is_zero() => {}
        _ => return Ok(false),
    }
    if shape.len() > RAW_FUSED_RANK_LIMIT {
        return Ok(false);
    }
    let src =
        RawStridedRef::new(src_data, shape, src_strides, src_offset).map_err(strided_error)?;
    let mut dst =
        RawStridedMut::new(dst_data, shape, dst_strides, dst_offset).map_err(strided_error)?;
    let (dst, src) = (&mut dst, &src);
    match (action, source_conjugate) {
        (RawStridedAction::Copy, conjugate) => {
            let plan = CopyPlan::compile(shape, dst_strides, src_strides).map_err(strided_error)?;
            if conjugate {
                plan.execute_conj(dst, src, exec)
            } else {
                plan.execute(dst, src, exec)
            }
        }
        // Why not `replay_map_raw` with the caller's token: it takes axes
        // unfused, and Strided exposes no public pair fusion; see the
        // upstream request.
        (RawStridedAction::CopyScale { alpha }, false) => copy_scale_raw(dst, src, alpha),
        (RawStridedAction::CopyScale { alpha }, true) => copy_scale_conj_raw(dst, src, alpha),
        (RawStridedAction::Axpy { alpha }, false) => axpy_raw(dst, src, alpha),
        (RawStridedAction::Axpy { alpha }, true) => axpy_conj_raw(dst, src, alpha),
        (RawStridedAction::Axpby { .. }, _) => return Ok(false),
    }
    .map(|()| true)
    .map_err(strided_error)
}

/// Whether every non-unit destination axis, taken in ascending `|stride|`
/// order, has a stride beyond the offset span of all smaller-stride axes.
/// Such a layout is injective, so each destination slot is written once and
/// traversal order cannot change a value.
///
/// Why not Strided's `validate_destination_layout_without_alloc`: it also
/// accepts interleaved injective layouts through an `O(block²)` pairwise scan,
/// and `CopyPlan::compile` then re-proves them with an allocating exact check.
/// Separated layouts are the ones both decide in `O(rank²)` without
/// allocating; interleaved layouts keep symtn's `O(n)` loop.
pub(crate) fn destination_axes_separated(shape: &[usize], strides: &[isize]) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let mut span = 0usize;
    let mut previous: Option<(usize, usize)> = None;
    loop {
        let mut next: Option<((usize, usize), usize)> = None;
        for (axis, (&dim, &stride)) in shape.iter().zip(strides).enumerate() {
            let key = (stride.unsigned_abs(), axis);
            if dim > 1
                && previous.is_none_or(|previous| key > previous)
                && next.is_none_or(|(best, _)| key < best)
            {
                next = Some((key, dim));
            }
        }
        let Some(((stride, axis), dim)) = next else {
            return true;
        };
        if stride <= span {
            return false;
        }
        match stride
            .checked_mul(dim - 1)
            .and_then(|extent| span.checked_add(extent))
        {
            Some(covered) => span = covered,
            None => return false,
        }
        previous = Some((stride, axis));
    }
}

/// Overflow signal for the per-element strided offset helpers.
///
/// Fieldless on purpose: these helpers run once per element on the
/// scale and bilinear recurse paths, where returning
/// `Result<_, OperationError>` (536 bytes) forced a per-element sret move +
/// drop that dominated the profile. This ZST-sized error keeps
/// the hot `Result` pointer-small.
///
/// Why-not shrink `OperationError` itself: that would ripple through every operation call site; a local error confined to
/// this helper family fixes the hot path without touching the shared enum.
#[derive(Clone, Copy, Debug)]
enum OffsetError {
    /// index/stride `isize` arithmetic overflowed.
    ElementCount,
    /// signed offset did not fit back into `usize`.
    Offset,
}

impl From<OffsetError> for OperationError {
    fn from(err: OffsetError) -> Self {
        // Map to the exact OperationError variants and messages every `?` call
        // site reports.
        match err {
            OffsetError::ElementCount => OperationError::ElementCountOverflow,
            OffsetError::Offset => OperationError::OffsetOverflow { value: usize::MAX },
        }
    }
}

fn checked_strided_offset(base: isize, index: usize, stride: isize) -> Result<isize, OffsetError> {
    let index = isize::try_from(index).map_err(|_| OffsetError::ElementCount)?;
    base.checked_add(index.checked_mul(stride).ok_or(OffsetError::ElementCount)?)
        .ok_or(OffsetError::ElementCount)
}

fn checked_offset_to_index(offset: isize) -> Result<usize, OffsetError> {
    usize::try_from(offset).map_err(|_| OffsetError::Offset)
}

fn is_column_major_contiguous(shape: &[usize], strides: &[isize]) -> Result<bool, OperationError> {
    let mut expected = 1isize;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim > 1 && stride != expected {
            return Ok(false);
        }
        let dim = isize::try_from(dim).map_err(|_| OperationError::ElementCountOverflow)?;
        expected = expected
            .checked_mul(dim)
            .ok_or_else(|| OperationError::ElementCountOverflow)?;
    }
    Ok(true)
}

fn strided_linear_offset(
    mut linear: usize,
    shape: &[usize],
    strides: &[isize],
    base: isize,
) -> Result<usize, OperationError> {
    let mut offset = base;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        let coord = if dim == 0 { 0 } else { linear % dim };
        if let Some(quotient) = linear.checked_div(dim) {
            linear = quotient;
        }
        let coord = isize::try_from(coord).map_err(|_| OperationError::ElementCountOverflow)?;
        offset = offset
            .checked_add(
                coord
                    .checked_mul(stride)
                    .ok_or_else(|| OperationError::ElementCountOverflow)?,
            )
            .ok_or_else(|| OperationError::ElementCountOverflow)?;
    }
    usize::try_from(offset).map_err(|_| OperationError::OffsetOverflow { value: usize::MAX })
}

#[cfg(test)]
mod tests;
