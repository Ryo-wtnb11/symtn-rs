use core::mem::MaybeUninit;
use core::ops::{Add, Mul};

use num_traits::{One, Zero};
use symtn_core::BlockStructure;

use crate::host_scalar_kernels::validate_trace_source_bounds;
use crate::owned_overwrite_buffer::initialize_owned;
use crate::{ConjugateValue, OperationError, RecouplingCoefficientAction, TransformScale};

const TRACE_TILE_ELEMENTS: usize = 256;

/// Borrowed producer geometry for the trace writer.
///
/// Destination addresses and physical coverage are derived from the supplied
/// block structure; this type carries only source traversal and coefficient
/// data compiled by `symtn-tensors`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct OwnedTraceTerm<'a, C> {
    dst_block: usize,
    src_offset: isize,
    output_shape: &'a [usize],
    trace_shape: &'a [usize],
    src_output_strides: &'a [isize],
    src_trace_strides: &'a [isize],
    coefficient: C,
}

impl<'a, C> OwnedTraceTerm<'a, C> {
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dst_block: usize,
        src_offset: isize,
        output_shape: &'a [usize],
        trace_shape: &'a [usize],
        src_output_strides: &'a [isize],
        src_trace_strides: &'a [isize],
        coefficient: C,
    ) -> Self {
        Self {
            dst_block,
            src_offset,
            output_shape,
            trace_shape,
            src_output_strides,
            src_trace_strides,
            coefficient,
        }
    }
}

/// The blocks of one trace and the terms that feed each destination block,
/// in the order they are added.
struct TracePlan<'s, 't, C, F> {
    dst_structure: &'s BlockStructure,
    source_conjugate: bool,
    producer_indices: &'s [usize],
    producer_offsets: &'s [usize],
    term_at: F,
    _term: core::marker::PhantomData<&'t C>,
}

impl<'s, 't, C: Copy + 't, F> TracePlan<'s, 't, C, F>
where
    F: Fn(usize) -> OwnedTraceTerm<'t, C>,
{
    #[allow(clippy::too_many_arguments)]
    fn compile(
        dst_structure: &'s BlockStructure,
        dst_nout: usize,
        src_structure: &'s BlockStructure,
        src_len: usize,
        source_conjugate: bool,
        term_count: usize,
        producer_indices: &'s [usize],
        producer_offsets: &'s [usize],
        term_at: F,
    ) -> Result<Option<Self>, OperationError> {
        let required_len = dst_structure.required_len();
        let expected_src_len = src_structure.required_len();
        if src_len != expected_src_len {
            return Err(OperationError::ElementCountMismatch {
                expected: expected_src_len,
                actual: src_len,
            });
        }

        let Some(regions) = dst_structure
            .coupled_sector_regions(dst_nout)
            .map_err(OperationError::from_core_preserving_context)?
        else {
            return Ok(None);
        };
        let mut covered_end = 0usize;
        for region in regions.iter() {
            let range = region.range();
            if range.start != covered_end || range.end > required_len {
                return Ok(None);
            }
            covered_end = range.end;
        }
        if covered_end != required_len {
            return Ok(None);
        }

        let block_count = dst_structure.block_count();
        let expected_offsets = block_count
            .checked_add(1)
            .ok_or(OperationError::ElementCountOverflow)?;
        if producer_offsets.len() != expected_offsets {
            return Err(OperationError::InvalidArgument {
                message: "invalid owned trace producer offsets",
            });
        }
        if producer_indices.len() != term_count {
            return Err(OperationError::CoefficientCountMismatch {
                expected: term_count,
                actual: producer_indices.len(),
            });
        }
        let mut next_producer = 0usize;
        for block_index in 0..block_count {
            let start = producer_offsets[block_index];
            let end = producer_offsets[block_index + 1];
            if start != next_producer || end > producer_indices.len() {
                return Err(OperationError::InvalidArgument {
                    message: "invalid owned trace producer partition",
                });
            }
            let mut previous = None;
            for &term_index in &producer_indices[start..end] {
                if term_index >= term_count || previous.is_some_and(|known| term_index <= known) {
                    return Err(OperationError::InvalidArgument {
                        message: "invalid owned trace producer order",
                    });
                }
                let term = term_at(term_index);
                if term.dst_block != block_index {
                    return Err(OperationError::StructureMismatch {
                        tensor: "trace destination",
                    });
                }
                previous = Some(term_index);
            }
            next_producer = end;
        }
        if next_producer != producer_indices.len() {
            return Err(OperationError::InvalidArgument {
                message: "incomplete owned trace producer partition",
            });
        }

        for term_index in 0..term_count {
            validate_term(&term_at(term_index), dst_structure, src_len)?;
        }

        Ok(Some(Self {
            dst_structure,
            source_conjugate,
            producer_indices,
            producer_offsets,
            term_at,
            _term: core::marker::PhantomData,
        }))
    }

    /// Writes every destination block element once: `beta` times its old
    /// value (not loaded for a zero `beta`), then every traced element of
    /// every producer, added one by one in producer order. A `beta` of one
    /// leaves blocks without producers alone.
    fn write<S, D>(
        &self,
        dst: &mut [S],
        src: &[D],
        alpha: D,
        beta: D,
        load: impl Fn(&S) -> D,
        store: impl Fn(&mut S, D),
    ) where
        D: Copy
            + Add<D, Output = D>
            + Mul<D, Output = D>
            + Zero
            + One
            + PartialEq
            + ConjugateValue
            + RecouplingCoefficientAction<C>,
    {
        // Why not size scratch to the largest block: that can become another
        // output-sized allocation and zero pass. This fixed tile is reused for
        // every block and bounds stack use independently of tensor geometry.
        let mut tile = [D::zero(); TRACE_TILE_ELEMENTS];
        for block_index in 0..self.dst_structure.block_count() {
            let block = self
                .dst_structure
                .block(block_index)
                .expect("trace destination blocks were preflighted");
            let element_count = block
                .element_count()
                .expect("trace destination sizes were preflighted");
            let producers = &self.producer_indices
                [self.producer_offsets[block_index]..self.producer_offsets[block_index + 1]];
            if producers.is_empty() && beta.is_one() {
                continue;
            }
            let run_at = |linear| {
                let stride = |axis: usize| block.strides()[axis] as isize;
                Run::at(linear, block.shape(), stride, block.offset() as isize)
            };
            for tile_start in (0..element_count).step_by(TRACE_TILE_ELEMENTS) {
                let len = TRACE_TILE_ELEMENTS.min(element_count - tile_start);
                let tile = &mut tile[..len];
                if beta.is_zero() {
                    tile.fill(D::zero());
                } else {
                    for_each_run(tile, tile_start, run_at, |values, run| {
                        for (k, value) in values.iter_mut().enumerate() {
                            *value = load(&dst[run.index(k)]);
                        }
                    });
                    if !beta.is_one() {
                        for value in tile.iter_mut() {
                            *value = beta * *value;
                        }
                    }
                }
                for &producer in producers {
                    self.add_term(tile, tile_start, &(self.term_at)(producer), src, alpha);
                }
                // Why not append in physical order: one canonical sector matrix
                // interleaves tree blocks by column, requiring a tree-pair
                // lookup and producer restart for every block-column slice.
                for_each_run(tile, tile_start, run_at, |values, run| {
                    for (k, &mut value) in values.iter_mut().enumerate() {
                        let index = run.index(k);
                        #[cfg(test)]
                        crate::probe::observe_write(crate::probe::Writer::Trace, index);
                        store(&mut dst[index], value);
                    }
                });
            }
        }
    }

    /// Adds the traced elements of `term` to `tile`, the elements of its
    /// destination block from `tile_start` on.
    fn add_term<D>(
        &self,
        tile: &mut [D],
        tile_start: usize,
        term: &OwnedTraceTerm<'t, C>,
        src: &[D],
        alpha: D,
    ) where
        D: Copy
            + Add<D, Output = D>
            + Mul<D, Output = D>
            + Zero
            + One
            + PartialEq
            + ConjugateValue
            + RecouplingCoefficientAction<C>,
    {
        // TensorKit's `_trace_permute!` skips a zero coefficient and otherwise
        // folds `α′ = α * coeff`, keeping the coefficient in its own type; then
        // TensorOperations' `stridedtensortrace!` adds `scale(aᵢ, α′)` for every
        // traced element into `C` (`_mapreducedim!(Scaler(α′), Adder(), …)`).
        // Why not scale the traced sum once: `α′ * Σ aᵢ` overflows where
        // `Σ α′ aᵢ` does not, and `0 * inf` is NaN where `scale` gives zero.
        if D::coefficient_as_data(term.coefficient).is_zero() {
            return;
        }
        let scale = TransformScale::new(alpha, term.coefficient);
        let (traced, outer_shape) = term.trace_shape.split_first().unwrap_or((&1, &[]));
        let (step, outer_strides) = term.src_trace_strides.split_first().unwrap_or((&0, &[]));
        let outer: usize = outer_shape.iter().product();
        let run_at = |linear| {
            let stride = |axis: usize| term.src_output_strides[axis];
            Run::at(linear, term.output_shape, stride, term.src_offset)
        };
        for_each_run(tile, tile_start, run_at, |values, run| {
            for (k, value) in values.iter_mut().enumerate() {
                let mut sum = *value;
                for position in 0..outer {
                    let base = run.start + k as isize * run.step;
                    let base = offset_of(position, outer_shape, |axis| outer_strides[axis], base);
                    for diagonal in 0..*traced {
                        let index = (base + diagonal as isize * step) as usize;
                        sum = sum + scale.scale(src[index].maybe_conj(self.source_conjugate));
                    }
                }
                *value = sum;
            }
        });
    }
}

/// Consecutive elements of a strided block along its axis 0.
#[derive(Clone, Copy)]
struct Run {
    start: isize,
    step: isize,
    len: usize,
}

impl Run {
    /// From the element `linear` of a nonempty block to the end of its axis 0.
    #[inline]
    fn at(linear: usize, shape: &[usize], stride: impl Fn(usize) -> isize, offset: isize) -> Self {
        let Some((&extent, outer)) = shape.split_first() else {
            return Self {
                start: offset,
                step: 0,
                len: 1,
            };
        };
        let (first, step) = (linear % extent, stride(0));
        Self {
            start: offset_of(linear / extent, outer, |axis| stride(axis + 1), offset)
                + first as isize * step,
            step,
            len: extent - first,
        }
    }

    #[inline]
    fn index(&self, k: usize) -> usize {
        (self.start + k as isize * self.step) as usize
    }
}

/// `run` on every part of `tile` along axis 0 of the block that `run_at`
/// addresses; `tile` holds the block's elements from `tile_start` on.
#[inline]
fn for_each_run<D>(
    tile: &mut [D],
    tile_start: usize,
    run_at: impl Fn(usize) -> Run,
    mut run: impl FnMut(&mut [D], Run),
) {
    let mut done = 0;
    while done < tile.len() {
        let part = run_at(tile_start + done);
        let end = tile.len().min(done + part.len);
        run(&mut tile[done..end], part);
        done = end;
    }
}

/// Attempts the private-initialization owned CPU trace path.
///
/// `Ok(None)` means canonical physical coverage was not proved and no output
/// allocation occurred. Callers must use their initialized fallback with the
/// already-compiled trace structure.
///
/// Why not require a concrete cross-crate term slice: geometry and
/// coefficients live in separate compiled structures, so materializing one
/// would allocate on every call. `term_at` is a read-only metadata accessor;
/// it never receives output storage, an address writer, or commit control.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn try_tensortrace_owned_raw<'s, 't, D, C, F>(
    dst_structure: &'s BlockStructure,
    dst_nout: usize,
    src_structure: &'s BlockStructure,
    src: &[D],
    source_conjugate: bool,
    term_count: usize,
    producer_indices: &'s [usize],
    producer_offsets: &'s [usize],
    term_at: F,
    alpha: D,
) -> Result<Option<Vec<D>>, OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + RecouplingCoefficientAction<C>,
    C: Copy + 't,
    F: Fn(usize) -> OwnedTraceTerm<'t, C>,
{
    let Some(plan) = TracePlan::compile(
        dst_structure,
        dst_nout,
        src_structure,
        src.len(),
        source_conjugate,
        term_count,
        producer_indices,
        producer_offsets,
        term_at,
    )?
    else {
        return Ok(None);
    };
    initialize_owned(dst_structure.required_len(), |dst| {
        let store = |slot: &mut MaybeUninit<D>, value| {
            slot.write(value);
        };
        // A zero `beta` loads nothing.
        plan.write(dst, src, alpha, D::zero(), |_| D::zero(), store);
        Ok(())
    })
    .map(Some)
}

/// `dst = alpha * trace(src) + beta * dst` over every block of
/// `dst_structure`, whatever its layout; elements of no block are left alone.
/// A zero `beta` does not read `dst`.
///
/// The terms are those of [`try_tensortrace_owned_raw`], already proved in
/// bounds by the structure they were compiled with; only debug builds
/// re-check them, before the first write.
///
/// # Panics
///
/// If a term reaches outside `dst` or `src`, a release build panics on
/// bounds-checked slice indexing, possibly after partial writes; it is never
/// undefined behavior.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn tensortrace_into_raw<'s, 't, D, C, F>(
    dst_structure: &'s BlockStructure,
    dst: &mut [D],
    src: &[D],
    source_conjugate: bool,
    producer_indices: &'s [usize],
    producer_offsets: &'s [usize],
    term_at: F,
    alpha: D,
    beta: D,
) -> Result<(), OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + RecouplingCoefficientAction<C>,
    C: Copy + 't,
    F: Fn(usize) -> OwnedTraceTerm<'t, C>,
{
    #[cfg(any(test, debug_assertions))]
    for &term in producer_indices {
        validate_term(&term_at(term), dst_structure, src.len())?;
    }
    let plan = TracePlan {
        dst_structure,
        source_conjugate,
        producer_indices,
        producer_offsets,
        term_at,
        _term: core::marker::PhantomData,
    };
    let store = |slot: &mut D, value| *slot = value;
    plan.write(dst, src, alpha, beta, |&value| value, store);
    Ok(())
}

fn validate_term<C>(
    term: &OwnedTraceTerm<'_, C>,
    dst_structure: &BlockStructure,
    src_len: usize,
) -> Result<(), OperationError> {
    let dst_block = dst_structure
        .block(term.dst_block)
        .map_err(OperationError::from_core_preserving_context)?;
    if term.output_shape != dst_block.shape() {
        return Err(OperationError::ShapeMismatch {
            dst: dst_block.shape().to_vec(),
            src: term.output_shape.to_vec(),
        });
    }
    if term.output_shape.len() != term.src_output_strides.len() {
        return Err(OperationError::RankMismatch {
            expected: term.output_shape.len(),
            actual: term.src_output_strides.len(),
        });
    }
    if term.trace_shape.len() != term.src_trace_strides.len() {
        return Err(OperationError::RankMismatch {
            expected: term.trace_shape.len(),
            actual: term.src_trace_strides.len(),
        });
    }
    let output_len = crate::strided::element_count(term.output_shape)?;
    let dst_len = dst_block
        .element_count()
        .map_err(OperationError::from_core_preserving_context)?;
    if output_len != dst_len {
        return Err(OperationError::ElementCountMismatch {
            expected: dst_len,
            actual: output_len,
        });
    }
    crate::strided::element_count(term.trace_shape)?;
    if output_len == 0 {
        return Ok(());
    }
    validate_trace_source_bounds(
        src_len,
        term.src_offset,
        term.output_shape,
        term.src_output_strides,
        term.trace_shape,
        term.src_trace_strides,
    )
}

/// The offset of the element `linear` of a strided block, axis 0 fastest.
#[inline]
fn offset_of(
    mut linear: usize,
    shape: &[usize],
    stride: impl Fn(usize) -> isize,
    mut offset: isize,
) -> isize {
    for (axis, &dim) in shape.iter().enumerate() {
        offset += (linear % dim) as isize * stride(axis);
        linear /= dim;
    }
    offset
}

#[cfg(test)]
mod tests;
