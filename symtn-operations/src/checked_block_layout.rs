//! Bounds-checked strided updates of one block whose layout the caller has
//! not proved in bounds (lazy-adjoint add and materialization, degeneracy
//! restriction).
//!
//! The layout is normalized once, jointly over the destination and every
//! source, while the caller's strides are converted, and one span walk then
//! updates the block from all sources. This is the shape of Strided.jl's
//! `_mapreduce_fuse!`/`_mapreduce_order!` (`src/mapreduce.jl`), which
//! TensorOperations' strided backend runs: axes fuse only where every array's
//! strides agree, and the loop order is chosen once over all arrays.

use core::mem::MaybeUninit;
use core::ops::{Add, Mul};

use num_traits::{One, Zero};
use smallvec::SmallVec;

use crate::host_scalar_kernels::{
    raw_action_span, raw_strided_action, validate_raw_strided_bounds,
};
use crate::kernel_adapter::movement::{span, with_conjugation, Uninit, Write};
use crate::kernel_adapter::BakedFusedLayout;
use crate::scalar::scale_value;
use crate::{ConjugateValue, OperationError};

/// Layout passes and span walks of the checked block entries on this thread.
///
/// Why test builds only (`cfg(test)` or the `testing` feature): the probe
/// would sit once per block on the eager path whose per-block fixed cost it
/// exists to bound.
fn convert(stride: usize) -> Result<isize, OperationError> {
    isize::try_from(stride).map_err(|_| OperationError::ElementCountOverflow)
}

/// One block's loop layout against a destination and one or two sources.
///
/// Inline capacity 16: one of these lives per op, not per block, so the
/// stack cost is fixed at about 0.7 KiB, and every block of rank at most 16
/// is updated without a heap allocation, as the per-element kernel this path
/// replaced was. Past 16 non-unit axes the four stride buffers spill once
/// per op and are reused across its blocks.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct CheckedBlockLayout {
    dims: SmallVec<[usize; 16]>,
    dst_strides: SmallVec<[isize; 16]>,
    lhs_strides: SmallVec<[isize; 16]>,
    /// Empty after [`Self::fill_one`].
    rhs_strides: SmallVec<[isize; 16]>,
    index: SmallVec<[usize; 16]>,
}

impl CheckedBlockLayout {
    /// Normalizes `shape` against the destination and one source, whose
    /// strides `strides(axis)` returns as `(destination, source)`.
    pub(crate) fn fill_one(
        &mut self,
        shape: &[usize],
        mut strides: impl FnMut(usize) -> Result<(usize, usize), OperationError>,
    ) -> Result<(), OperationError> {
        self.fill(shape, false, |axis| {
            let (destination, source) = strides(axis)?;
            Ok((convert(destination)?, convert(source)?, 0))
        })
    }

    /// Normalizes `shape` against the destination and two sources, whose
    /// strides `strides(axis)` returns as `(destination, lhs, rhs)`.
    ///
    /// [`Self::tensoradd`] then reads the `lhs` strides.
    pub(crate) fn fill_two(
        &mut self,
        shape: &[usize],
        mut strides: impl FnMut(usize) -> Result<(usize, usize, usize), OperationError>,
    ) -> Result<(), OperationError> {
        self.fill(shape, true, |axis| {
            let (destination, lhs, rhs) = strides(axis)?;
            Ok((convert(destination)?, convert(lhs)?, convert(rhs)?))
        })
    }

    /// Every axis' strides are converted, extent-one axes included, before
    /// any write, so an unrepresentable stride is an error for the block
    /// whatever its extents. Extent-one axes are then dropped, the rest are
    /// placed in destination-stride order as they are read, and adjacent axes
    /// fuse where every operand's strides agree. Reachable offsets are
    /// unchanged, so bounds checked on this layout are the original bounds.
    fn fill(
        &mut self,
        shape: &[usize],
        two: bool,
        mut strides: impl FnMut(usize) -> Result<(isize, isize, isize), OperationError>,
    ) -> Result<(), OperationError> {
        self.dims.clear();
        self.dst_strides.clear();
        self.lhs_strides.clear();
        self.rhs_strides.clear();
        let mut count = Some(1usize);
        let mut empty = false;
        for (axis, &extent) in shape.iter().enumerate() {
            let (dst, lhs, rhs) = strides(axis)?;
            count = count.and_then(|count| count.checked_mul(extent));
            empty |= extent == 0;
            if extent == 1 {
                continue;
            }
            let mut position = self.dims.len();
            while position > 0 && self.dst_strides[position - 1] > dst {
                position -= 1;
            }
            self.dims.insert(position, extent);
            self.dst_strides.insert(position, dst);
            self.lhs_strides.insert(position, lhs);
            if two {
                self.rhs_strides.insert(position, rhs);
            }
        }
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::LayoutPass, 1);
        if empty || self.dims.is_empty() {
            self.dims.clear();
            self.dst_strides.clear();
            self.lhs_strides.clear();
            self.rhs_strides.clear();
            self.dims.push(usize::from(!empty));
            self.dst_strides.push(0);
            self.lhs_strides.push(0);
            if two {
                self.rhs_strides.push(0);
            }
            return Ok(());
        }
        count.ok_or(OperationError::ElementCountOverflow)?;
        let mut fused = 0usize;
        for axis in 1..self.dims.len() {
            let extent = self.dims[fused] as isize;
            let agrees =
                |strides: &[isize]| strides[fused].checked_mul(extent) == Some(strides[axis]);
            if agrees(&self.dst_strides)
                && agrees(&self.lhs_strides)
                && (!two || agrees(&self.rhs_strides))
            {
                // Cannot overflow: the product of every extent was checked.
                self.dims[fused] *= self.dims[axis];
            } else {
                fused += 1;
                self.dims[fused] = self.dims[axis];
                self.dst_strides[fused] = self.dst_strides[axis];
                self.lhs_strides[fused] = self.lhs_strides[axis];
                if two {
                    self.rhs_strides[fused] = self.rhs_strides[axis];
                }
            }
        }
        let rank = fused + 1;
        self.dims.truncate(rank);
        self.dst_strides.truncate(rank);
        self.lhs_strides.truncate(rank);
        self.rhs_strides.truncate(if two { rank } else { 0 });
        Ok(())
    }

    /// `dst = alpha * op(src) + beta * dst` over the filled block, reading the
    /// source through the `lhs` strides. Both reachable extents are checked,
    /// then one span walk runs the scalar kernels' action, so `alpha = 1,
    /// beta = 0` stays a bit-exact copy rather than `1 * src`.
    #[allow(clippy::too_many_arguments)]
    pub fn tensoradd<T>(
        &mut self,
        dst_data: &mut [T],
        src_data: &[T],
        dst_offset: isize,
        src_offset: isize,
        source_conjugate: bool,
        alpha: T,
        beta: T,
    ) -> Result<(), OperationError>
    where
        T: Copy + Add<T, Output = T> + Mul<T, Output = T> + PartialEq + Zero + One + ConjugateValue,
    {
        validate_raw_strided_bounds(dst_data.len(), &self.dims, &self.dst_strides, dst_offset)?;
        validate_raw_strided_bounds(src_data.len(), &self.dims, &self.lhs_strides, src_offset)?;
        self.walk_one(
            dst_data,
            src_data,
            false,
            dst_offset,
            src_offset,
            source_conjugate,
            alpha,
            beta,
        );
        Ok(())
    }

    /// `dst = act(alpha, op_l(lhs))`, then `dst = dst + beta * op_r(rhs)`,
    /// over a block filled by [`Self::fill_two`].
    ///
    /// Each destination element is computed as that exact two-step sequence,
    /// `op_l(l) + beta * op_r(r)` when `alpha` is one and
    /// `alpha * op_l(l) + beta * op_r(r)` otherwise, in one span walk. Why
    /// `beta` is multiplied even when it is one: the second step is the
    /// scalar kernels' `Axpy`, which always scales, and `1 * (inf + 0i)` is
    /// observable. When the destination layout is not proved to reach each
    /// element once, the two steps run as two walks, so repeated destination
    /// elements accumulate as they did.
    ///
    /// All three reachable extents are checked before any write. The two
    /// sources may alias each other.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_two_source<T>(
        &mut self,
        dst_data: &mut [T],
        lhs_data: &[T],
        rhs_data: &[T],
        dst_offset: isize,
        lhs_offset: isize,
        rhs_offset: isize,
        lhs_conjugate: bool,
        rhs_conjugate: bool,
        alpha: T,
        beta: T,
    ) -> Result<(), OperationError>
    where
        T: Copy + Add<T, Output = T> + Mul<T, Output = T> + PartialEq + Zero + One + ConjugateValue,
    {
        if self.rhs_strides.len() != self.dims.len() {
            return Err(OperationError::InvalidArgument {
                message: "two-source block add needs a layout filled for two sources",
            });
        }
        validate_raw_strided_bounds(dst_data.len(), &self.dims, &self.dst_strides, dst_offset)?;
        validate_raw_strided_bounds(lhs_data.len(), &self.dims, &self.lhs_strides, lhs_offset)?;
        validate_raw_strided_bounds(rhs_data.len(), &self.dims, &self.rhs_strides, rhs_offset)?;
        if !reaches_each_element_once(&self.dims, &self.dst_strides) {
            self.walk_one(
                dst_data,
                lhs_data,
                false,
                dst_offset,
                lhs_offset,
                lhs_conjugate,
                alpha,
                T::zero(),
            );
            self.walk_one(
                dst_data,
                rhs_data,
                true,
                dst_offset,
                rhs_offset,
                rhs_conjugate,
                beta,
                T::one(),
            );
            return Ok(());
        }
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::SpanWalk, 1);
        let op_l = move |value: T| value.maybe_conj(lhs_conjugate);
        let op_r = move |value: T| value.maybe_conj(rhs_conjugate);
        let Self {
            dims,
            dst_strides,
            lhs_strides,
            rhs_strides,
            index,
        } = self;
        index.resize(dims.len(), 0);
        macro_rules! run {
            ($combine:expr) => {
                apply_fused_triple_slices(
                    dst_data,
                    lhs_data,
                    rhs_data,
                    dims,
                    [dst_strides, lhs_strides, rhs_strides],
                    [dst_offset, lhs_offset, rhs_offset],
                    index,
                    $combine,
                )
            };
        }
        if alpha.is_one() {
            run!(move |dst: &mut T, lhs: T, rhs: T| {
                *dst = op_l(lhs) + scale_value(op_r(rhs), beta);
            });
        } else {
            run!(move |dst: &mut T, lhs: T, rhs: T| {
                *dst = scale_value(op_l(lhs), alpha) + scale_value(op_r(rhs), beta);
            });
        }
        Ok(())
    }

    /// [`Self::tensoradd`] with `beta = 0` into uninitialized storage: every
    /// element the filled destination layout reaches is written, from the
    /// same `op(src)` (times `alpha` unless it is one) the initialized walk
    /// stores, and none is read.
    ///
    /// Crate-private: coverage of an owned buffer is proved by the caller
    /// (`owned_blocks`), not by this walk.
    pub(crate) fn copy_uninit<T>(
        &mut self,
        dst_data: &mut [MaybeUninit<T>],
        src_data: &[T],
        dst_offset: isize,
        src_offset: isize,
        source_conjugate: bool,
        alpha: T,
    ) -> Result<(), OperationError>
    where
        T: Copy + Mul<T, Output = T> + PartialEq + Zero + One + ConjugateValue,
    {
        validate_raw_strided_bounds(dst_data.len(), &self.dims, &self.dst_strides, dst_offset)?;
        validate_raw_strided_bounds(src_data.len(), &self.dims, &self.lhs_strides, src_offset)?;
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::SpanWalk, 1);
        let Self {
            dims,
            dst_strides,
            lhs_strides,
            index,
            ..
        } = self;
        index.resize(dims.len(), 0);
        let layout =
            BakedFusedLayout::from_compiled_normalized_slices(dims, dst_strides, lhs_strides, None);
        if alpha.is_one() {
            with_conjugation!(T, source_conjugate, |map| span::<Uninit, _, T>(
                dst_data,
                src_data,
                layout,
                dst_offset,
                src_offset,
                index,
                &Write(map),
            ));
        } else {
            span::<Uninit, _, T>(
                dst_data,
                src_data,
                layout,
                dst_offset,
                src_offset,
                index,
                &Write(move |value: T| scale_value(value.maybe_conj(source_conjugate), alpha)),
            );
        }
        Ok(())
    }

    /// [`Self::add_two_source`] into uninitialized storage, in its single
    /// walk: the destination layout must reach each element at most once,
    /// which is rejected before any write otherwise, so no element is read.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_two_source_uninit<T>(
        &mut self,
        dst_data: &mut [MaybeUninit<T>],
        lhs_data: &[T],
        rhs_data: &[T],
        dst_offset: isize,
        lhs_offset: isize,
        rhs_offset: isize,
        lhs_conjugate: bool,
        rhs_conjugate: bool,
        alpha: T,
        beta: T,
    ) -> Result<(), OperationError>
    where
        T: Copy + Add<T, Output = T> + Mul<T, Output = T> + PartialEq + Zero + One + ConjugateValue,
    {
        if self.rhs_strides.len() != self.dims.len()
            || !reaches_each_element_once(&self.dims, &self.dst_strides)
        {
            return Err(OperationError::InvalidArgument {
                message: "uninitialized two-source block add needs a two-source, write-once layout",
            });
        }
        validate_raw_strided_bounds(dst_data.len(), &self.dims, &self.dst_strides, dst_offset)?;
        validate_raw_strided_bounds(lhs_data.len(), &self.dims, &self.lhs_strides, lhs_offset)?;
        validate_raw_strided_bounds(rhs_data.len(), &self.dims, &self.rhs_strides, rhs_offset)?;
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::SpanWalk, 1);
        let op_l = move |value: T| value.maybe_conj(lhs_conjugate);
        let op_r = move |value: T| value.maybe_conj(rhs_conjugate);
        let Self {
            dims,
            dst_strides,
            lhs_strides,
            rhs_strides,
            index,
        } = self;
        index.resize(dims.len(), 0);
        macro_rules! run {
            ($store:expr) => {
                apply_fused_triple_slices(
                    dst_data,
                    lhs_data,
                    rhs_data,
                    dims,
                    [dst_strides, lhs_strides, rhs_strides],
                    [dst_offset, lhs_offset, rhs_offset],
                    index,
                    $store,
                )
            };
        }
        if alpha.is_one() {
            run!(move |dst: &mut MaybeUninit<T>, lhs: T, rhs: T| {
                dst.write(op_l(lhs) + scale_value(op_r(rhs), beta));
            });
        } else {
            run!(move |dst: &mut MaybeUninit<T>, lhs: T, rhs: T| {
                dst.write(scale_value(op_l(lhs), alpha) + scale_value(op_r(rhs), beta));
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_one<T>(
        &mut self,
        dst_data: &mut [T],
        src_data: &[T],
        rhs: bool,
        dst_offset: isize,
        src_offset: isize,
        source_conjugate: bool,
        alpha: T,
        beta: T,
    ) where
        T: Copy + Add<T, Output = T> + Mul<T, Output = T> + PartialEq + Zero + One + ConjugateValue,
    {
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::SpanWalk, 1);
        let Self {
            dims,
            dst_strides,
            lhs_strides,
            rhs_strides,
            index,
        } = self;
        let src_strides = if rhs { rhs_strides } else { lhs_strides };
        index.resize(dims.len(), 0);
        raw_action_span(
            raw_strided_action(alpha, beta),
            source_conjugate,
            dst_data,
            src_data,
            BakedFusedLayout::from_compiled_normalized_slices(dims, dst_strides, src_strides, None),
            dst_offset,
            src_offset,
            index,
        );
    }
}

/// Whether a normalized layout reaches each element at most once: every
/// stride positive and at least the span of the faster axes. Sufficient, not
/// necessary; a `false` only costs the two-walk sequence.
fn reaches_each_element_once(dims: &[usize], strides: &[isize]) -> bool {
    let mut span = 1isize;
    for (&extent, &stride) in dims.iter().zip(strides) {
        if extent <= 1 {
            continue;
        }
        if stride < span {
            return false;
        }
        span = stride.saturating_mul(extent as isize);
    }
    true
}

/// The three-operand form of the span leaf: one odometer over the
/// normalized axes, the innermost axis as a contiguous run when all three
/// operands step by one.
#[allow(clippy::too_many_arguments)]
fn apply_fused_triple_slices<Dst, T, Combine>(
    dst_data: &mut [Dst],
    lhs_data: &[T],
    rhs_data: &[T],
    dims: &[usize],
    [dst_strides, lhs_strides, rhs_strides]: [&[isize]; 3],
    [dst_offset, lhs_offset, rhs_offset]: [isize; 3],
    index: &mut [usize],
    store: Combine,
) where
    T: Copy,
    Combine: Fn(&mut Dst, T, T),
{
    let rank = dims.len();
    if rank == 0 || dims.contains(&0) {
        return;
    }
    let inner_len = dims[0];
    let (inner_dst, inner_lhs, inner_rhs) = (dst_strides[0], lhs_strides[0], rhs_strides[0]);
    index.fill(0);
    let (mut dst_base, mut lhs_base, mut rhs_base) = (dst_offset, lhs_offset, rhs_offset);
    let contiguous = inner_dst == 1 && inner_lhs == 1 && inner_rhs == 1;
    loop {
        if contiguous {
            let dst = &mut dst_data[dst_base as usize..][..inner_len];
            let lhs = &lhs_data[lhs_base as usize..][..inner_len];
            let rhs = &rhs_data[rhs_base as usize..][..inner_len];
            for position in 0..inner_len {
                store(&mut dst[position], lhs[position], rhs[position]);
            }
        } else {
            // Why the bound stays `usize`: a zero-stride extent may exceed
            // `isize::MAX`, which a signed range end would wrap.
            for position in 0..inner_len {
                let position = position as isize;
                store(
                    &mut dst_data[(dst_base + position * inner_dst) as usize],
                    lhs_data[(lhs_base + position * inner_lhs) as usize],
                    rhs_data[(rhs_base + position * inner_rhs) as usize],
                );
            }
        }
        let mut axis = 1;
        loop {
            if axis >= rank {
                return;
            }
            index[axis] += 1;
            dst_base += dst_strides[axis];
            lhs_base += lhs_strides[axis];
            rhs_base += rhs_strides[axis];
            if index[axis] < dims[axis] {
                break;
            }
            let extent = dims[axis] as isize;
            dst_base -= extent * dst_strides[axis];
            lhs_base -= extent * lhs_strides[axis];
            rhs_base -= extent * rhs_strides[axis];
            index[axis] = 0;
            axis += 1;
        }
    }
}

#[cfg(test)]
mod tests;
