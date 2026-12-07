use core::convert::Infallible;
use core::mem::MaybeUninit;
use core::ops::Range;

#[cfg(test)]
use num_complex::Complex64;
use num_traits::Zero;
use strided_kernel::{CopyPlan, RawStridedMut, RawStridedRef, StridedError};

use crate::owned_overwrite_buffer::initialize_owned;
use crate::ConjugateValue;

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OwnedCatSide {
    Domain,
    Codomain,
}

/// Physical copy geometry compiled by the categorical concatenation authority.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OwnedCatCopy {
    source: usize,
    source_offset: usize,
    destination_offset: usize,
    rows: usize,
    cols: usize,
    source_row_stride: usize,
    source_column_stride: usize,
    destination_leading_dimension: usize,
    destination_region_start: usize,
    destination_region_end: usize,
    conjugate: bool,
}

impl OwnedCatCopy {
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: usize,
        source_offset: usize,
        destination_offset: usize,
        shape: [usize; 2],
        source_strides: [usize; 2],
        destination_leading_dimension: usize,
        destination_region: Range<usize>,
        conjugate: bool,
    ) -> Self {
        Self {
            source,
            source_offset,
            destination_offset,
            rows: shape[0],
            cols: shape[1],
            source_row_stride: source_strides[0],
            source_column_stride: source_strides[1],
            destination_leading_dimension,
            destination_region_start: destination_region.start,
            destination_region_end: destination_region.end,
            conjugate,
        }
    }

    #[doc(hidden)]
    pub fn source(&self) -> usize {
        self.source
    }

    #[doc(hidden)]
    pub fn source_offset(&self) -> usize {
        self.source_offset
    }

    #[doc(hidden)]
    pub fn destination_offset(&self) -> usize {
        self.destination_offset
    }

    #[doc(hidden)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[doc(hidden)]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[doc(hidden)]
    pub fn source_row_stride(&self) -> usize {
        self.source_row_stride
    }

    #[doc(hidden)]
    pub fn source_column_stride(&self) -> usize {
        self.source_column_stride
    }

    #[doc(hidden)]
    pub fn conjugate(&self) -> bool {
        self.conjugate
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum OwnedCatC64Source<'a> {
    F64(&'a [f64]),
    C64(&'a [Complex64]),
}

/// Returns `None` unless the compiled copies prove a complete physical overwrite.
#[doc(hidden)]
pub fn try_cat_owned_raw<D: ConjugateValue + Send + Sync>(
    mut exec: crate::host_pool::Exec<'_>,
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    sources: [&[D]; 2],
) -> Option<Vec<D>> {
    validate_owned_cat(
        required_len,
        side,
        copies,
        [sources[0].len(), sources[1].len()],
    )?;
    Some(initialize_infallible(required_len, |destination| {
        for copy in copies {
            write_same(exec.reborrow(), destination, sources[copy.source], copy);
        }
    }))
}

/// Validates the complete copy plan, then uses the existing dense copy kernel
/// and initializes each compact slab column before writing its stored diagonal.
#[doc(hidden)]
pub fn try_cat_owned_mixed_raw<D>(
    mut exec: crate::host_pool::Exec<'_>,
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    sources: [Option<&[D]>; 2],
    source_lengths: [usize; 2],
    compact_diagonals: &[Option<&[D]>],
) -> Option<Vec<D>>
where
    D: ConjugateValue + Send + Sync + Zero,
{
    if sources
        .iter()
        .zip(source_lengths)
        .any(|(source, len)| source.is_some_and(|values| values.len() != len))
        || validate_owned_cat(required_len, side, copies, source_lengths).is_none()
        || compact_diagonals.len() != copies.len()
        || copies.iter().enumerate().any(|(index, copy)| {
            sources[copy.source].is_none()
                && !compact_diagonals[index]
                    .is_some_and(|values| copy.rows == copy.cols && values.len() == copy.rows)
        })
    {
        return None;
    }
    Some(initialize_infallible(required_len, |destination| {
        for (copy_index, copy) in copies.iter().enumerate() {
            if let Some(source) = sources[copy.source] {
                write_same(exec.reborrow(), destination, source, copy);
            } else {
                let values = compact_diagonals[copy_index]
                    .expect("compact cat diagonal was admitted before output allocation");
                for column in 0..copy.cols {
                    let start =
                        copy.destination_offset + column * copy.destination_leading_dimension;
                    let cells = &mut destination[start..start + copy.rows];
                    cells[..column].fill(MaybeUninit::new(D::zero()));
                    cells[column].write(values[column]);
                    cells[column + 1..].fill(MaybeUninit::new(D::zero()));
                    #[cfg(test)]
                    observe_writes(start..start + copy.rows);
                }
            }
        }
    }))
}

fn initialize_infallible<D: Copy>(
    required_len: usize,
    write: impl FnOnce(&mut [MaybeUninit<D>]),
) -> Vec<D> {
    match initialize_owned(required_len, |destination| -> Result<(), Infallible> {
        write(destination);
        Ok(())
    }) {
        Ok(values) => values,
        Err(error) => match error {},
    }
}

fn validate_owned_cat(
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    source_lengths: [usize; 2],
) -> Option<()> {
    if copies.is_empty() {
        return (required_len == 0).then_some(());
    }

    let mut covered_end = 0usize;
    let mut copy_index = 0usize;
    while copy_index < copies.len() {
        let first = &copies[copy_index];
        let region_start = first.destination_region_start;
        let region_end = first.destination_region_end;
        let leading_dimension = first.destination_leading_dimension;
        if region_start != covered_end || region_end < region_start || region_end > required_len {
            return None;
        }
        let region_len = region_end.checked_sub(region_start)?;
        if leading_dimension == 0 {
            if region_len != 0 {
                return None;
            }
        } else if region_len % leading_dimension != 0 {
            return None;
        }
        let region_cols = region_len
            .checked_div(leading_dimension)
            .unwrap_or_default();
        let mut slab_extent = 0usize;
        let mut previous_source = None;

        while copy_index < copies.len()
            && copies[copy_index].destination_region_start == region_start
            && copies[copy_index].destination_region_end == region_end
        {
            let copy = &copies[copy_index];
            if copy.source >= source_lengths.len()
                || copy.destination_leading_dimension != leading_dimension
                || previous_source.is_some_and(|source| copy.source <= source)
                || !source_bounds_hold(copy, source_lengths[copy.source])
            {
                return None;
            }
            previous_source = Some(copy.source);

            match side {
                OwnedCatSide::Domain => {
                    if copy.rows != leading_dimension
                        || copy.destination_offset != region_start.checked_add(slab_extent)?
                    {
                        return None;
                    }
                    slab_extent = slab_extent.checked_add(copy.rows.checked_mul(copy.cols)?)?;
                }
                OwnedCatSide::Codomain => {
                    if copy.cols != region_cols
                        || copy.destination_offset != region_start.checked_add(slab_extent)?
                    {
                        return None;
                    }
                    slab_extent = slab_extent.checked_add(copy.rows)?;
                }
            }
            copy_index += 1;
        }

        let expected_extent = match side {
            OwnedCatSide::Domain => region_len,
            OwnedCatSide::Codomain => leading_dimension,
        };
        if slab_extent != expected_extent {
            return None;
        }
        covered_end = region_end;
    }

    (covered_end == required_len).then_some(())
}

fn source_bounds_hold(copy: &OwnedCatCopy, source_len: usize) -> bool {
    if copy.rows == 0 || copy.cols == 0 {
        return copy.source_offset <= source_len;
    }
    let Some(last_row) = (copy.rows - 1).checked_mul(copy.source_row_stride) else {
        return false;
    };
    let Some(last_column) = (copy.cols - 1).checked_mul(copy.source_column_stride) else {
        return false;
    };
    copy.source_offset
        .checked_add(last_row)
        .and_then(|offset| offset.checked_add(last_column))
        .is_some_and(|last| last < source_len)
}

fn write_same<D: ConjugateValue + Send + Sync>(
    exec: crate::host_pool::Exec<'_>,
    destination: &mut [MaybeUninit<D>],
    source: &[D],
    copy: &OwnedCatCopy,
) {
    if copy.rows == 0 || copy.cols == 0 {
        return;
    }
    if !copy.conjugate && copy.source_row_stride != 1 {
        // `validate_owned_cat` proved every source and destination slot in
        // bounds and `rows <= leading_dimension`, so strided's bounds and
        // injectivity checks cannot reject this layout. On `Ok`, strided
        // initializes every logical destination slot, which is the coverage
        // `initialize_owned` relies on; a panic here unwinds before its
        // `set_len`, as with the indexing panics of the loops below.
        copy_strided_rows(exec, destination, source, copy)
            .expect("owned cat geometry was validated");
        #[cfg(test)]
        for column in 0..copy.cols {
            let start = copy.destination_offset + column * copy.destination_leading_dimension;
            observe_writes(start..start + copy.rows);
        }
        return;
    }
    if !copy.conjugate
        && copy.source_row_stride == 1
        && copy.source_column_stride == copy.rows
        && copy.destination_leading_dimension == copy.rows
    {
        let element_count = copy.rows * copy.cols;
        #[cfg(test)]
        observe_writes(copy.destination_offset..copy.destination_offset + element_count);
        destination[copy.destination_offset..copy.destination_offset + element_count]
            .write_copy_of_slice(&source[copy.source_offset..copy.source_offset + element_count]);
        return;
    }
    for column in 0..copy.cols {
        let source_start = copy.source_offset + column * copy.source_column_stride;
        let destination_start =
            copy.destination_offset + column * copy.destination_leading_dimension;
        if !copy.conjugate && copy.source_row_stride == 1 {
            #[cfg(test)]
            observe_writes(destination_start..destination_start + copy.rows);
            destination[destination_start..destination_start + copy.rows]
                .write_copy_of_slice(&source[source_start..source_start + copy.rows]);
        } else {
            for row in 0..copy.rows {
                #[cfg(test)]
                observe_write(destination_start + row);
                destination[destination_start + row].write(
                    source[source_start + row * copy.source_row_stride].maybe_conj(copy.conjugate),
                );
            }
        }
    }
}

/// One compiled rank-2 strided copy into the uninitialized destination; the
/// replay allocates nothing at rank 2 (`RAW_FUSED_RANK_LIMIT` is 8).
fn copy_strided_rows<D: Copy + Send + Sync>(
    exec: crate::host_pool::Exec<'_>,
    destination: &mut [MaybeUninit<D>],
    source: &[D],
    copy: &OwnedCatCopy,
) -> strided_kernel::Result<()> {
    let signed = |value: usize| isize::try_from(value).map_err(|_| StridedError::OffsetOverflow);
    // A unit extent never advances its axis, and validation leaves its stride
    // unbounded, so it is zeroed rather than converted.
    let stride = |extent: usize, value: usize| if extent > 1 { signed(value) } else { Ok(0) };
    let dims = [copy.rows, copy.cols];
    let source_strides = [
        stride(copy.rows, copy.source_row_stride)?,
        stride(copy.cols, copy.source_column_stride)?,
    ];
    let destination_strides = [1, stride(copy.cols, copy.destination_leading_dimension)?];
    let source = RawStridedRef::new(source, &dims, &source_strides, signed(copy.source_offset)?)?;
    let mut destination = RawStridedMut::new(
        destination,
        &dims,
        &destination_strides,
        signed(copy.destination_offset)?,
    )?;
    let plan = CopyPlan::compile(&dims, &destination_strides, &source_strides)?;
    plan.execute_uninit(&mut destination, &source, exec)
}

#[cfg(test)]
fn write_widened(destination: &mut [MaybeUninit<Complex64>], source: &[f64], copy: &OwnedCatCopy) {
    if copy.rows == 0 || copy.cols == 0 {
        return;
    }
    for column in 0..copy.cols {
        let source_start = copy.source_offset + column * copy.source_column_stride;
        let destination_start =
            copy.destination_offset + column * copy.destination_leading_dimension;
        for row in 0..copy.rows {
            #[cfg(test)]
            observe_write(destination_start + row);
            destination[destination_start + row].write(Complex64::new(
                source[source_start + row * copy.source_row_stride],
                0.0,
            ));
        }
    }
}

#[cfg(test)]
fn observe_write(index: usize) {
    crate::probe::observe_write(crate::probe::Writer::Cat, index);
}

#[cfg(test)]
fn observe_writes(range: Range<usize>) {
    for index in range {
        observe_write(index);
    }
}

#[cfg(test)]
mod tests;
