use core::mem::MaybeUninit;
use core::ops::Range;

use num_traits::Zero;

use crate::host_vector::initialize_chunks;
use crate::{ConjugateValue, OperationError};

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

    /// This copy restricted to `rows` and `cols` of its block.
    fn part(&self, rows: Range<usize>, cols: Range<usize>) -> Self {
        Self {
            source_offset: self.source_offset
                + rows.start * self.source_row_stride
                + cols.start * self.source_column_stride,
            destination_offset: self.destination_offset
                + rows.start
                + cols.start * self.destination_leading_dimension,
            rows: rows.len(),
            cols: cols.len(),
            ..self.clone()
        }
    }

    /// Calls `write(part, row, column)` with disjoint parts that cover what
    /// this copy writes at the destination addresses `range`: at most a piece
    /// of a column at each end and the whole columns between them. `row` and
    /// `column` are the part's first ones in this copy, and the part's
    /// destination offset counts from `range.start`.
    fn for_parts_in(&self, range: &Range<usize>, mut write: impl FnMut(&Self, usize, usize)) {
        let mut emit = |rows: Range<usize>, cols: Range<usize>| {
            let (row, column) = (rows.start, cols.start);
            let mut part = self.part(rows, cols);
            part.destination_offset -= range.start;
            write(&part, row, column);
        };
        if range.start <= self.destination_region_start && self.destination_region_end <= range.end
        {
            return emit(0..self.rows, 0..self.cols);
        }
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        let (offset, stride) = (self.destination_offset, self.destination_leading_dimension);
        // The columns that end after the range's start and begin before its end.
        let mut first = (range.start + stride).saturating_sub(offset + self.rows) / stride;
        let mut end = (range.end.saturating_sub(offset).div_ceil(stride)).min(self.cols);
        if first >= end {
            return;
        }
        let top = range.start.saturating_sub(offset + first * stride);
        let bottom = (range.end - offset - (end - 1) * stride).min(self.rows);
        if end - first == 1 {
            return emit(top..bottom, first..end);
        }
        if top > 0 {
            emit(top..self.rows, first..first + 1);
            first += 1;
        }
        if bottom < self.rows {
            end -= 1;
            emit(0..bottom, end..end + 1);
        }
        if first < end {
            emit(0..self.rows, first..end);
        }
    }
}

/// The concatenation of `sources`, its elements written by the workers that
/// run the same chunks of every flat vector operation. `None` unless the
/// compiled copies prove a complete physical overwrite.
#[doc(hidden)]
pub fn try_cat_owned_raw<D: ConjugateValue + Send + Sync>(
    exec: crate::host_pool::Exec<'_>,
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    sources: [&[D]; 2],
) -> Result<Option<Vec<D>>, OperationError> {
    if validate_owned_cat(required_len, side, copies, sources.map(<[D]>::len)).is_none() {
        return Ok(None);
    }
    initialize_chunks(required_len, exec, |range, out| {
        for (_, copy) in copies_in(copies, &range) {
            copy.for_parts_in(&range, |part, _, _| {
                write_same(out, sources[copy.source], part)
            });
        }
    })
    .map(Some)
}

/// [`try_cat_owned_raw`] with a source given as `None` where it is the compact
/// diagonal `compact_diagonals[i]` of each of its copies `i`, whose other
/// elements are zero.
#[doc(hidden)]
pub fn try_cat_owned_mixed_raw<D>(
    exec: crate::host_pool::Exec<'_>,
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    sources: [Option<&[D]>; 2],
    source_lengths: [usize; 2],
    compact_diagonals: &[Option<&[D]>],
) -> Result<Option<Vec<D>>, OperationError>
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
        return Ok(None);
    }
    initialize_chunks(required_len, exec, |range, out| {
        for (index, copy) in copies_in(copies, &range) {
            copy.for_parts_in(&range, |part, row, column| {
                if let Some(source) = sources[copy.source] {
                    write_same(out, source, part);
                } else {
                    let values = compact_diagonals[index]
                        .expect("compact cat diagonal was admitted before output allocation");
                    write_diagonal(out, values, part, row, column);
                }
            });
        }
    })
    .map(Some)
}

/// The copies, with their indices, whose regions meet the destination
/// addresses `range`: regions are in address order.
fn copies_in<'a>(
    copies: &'a [OwnedCatCopy],
    range: &Range<usize>,
) -> impl Iterator<Item = (usize, &'a OwnedCatCopy)> {
    let first = copies.partition_point(|copy| copy.destination_region_end <= range.start);
    let end = range.end;
    (first..)
        .zip(&copies[first..])
        .take_while(move |(_, copy)| copy.destination_region_start < end)
}

/// Writes the part that starts at `row` and `column` of the square block with
/// `values` on its diagonal and zero elsewhere.
fn write_diagonal<D: Copy + Zero>(
    destination: &mut [MaybeUninit<D>],
    values: &[D],
    part: &OwnedCatCopy,
    row: usize,
    column: usize,
) {
    for offset in 0..part.cols {
        let start = part.destination_offset + offset * part.destination_leading_dimension;
        #[cfg(test)]
        observe_writes(start..start + part.rows);
        let cells = &mut destination[start..start + part.rows];
        let (above, rest) =
            cells.split_at_mut((column + offset).saturating_sub(row).min(part.rows));
        above.fill(MaybeUninit::new(D::zero()));
        if column + offset < row {
            rest.fill(MaybeUninit::new(D::zero()));
        } else if let Some((on, below)) = rest.split_first_mut() {
            on.write(values[column + offset]);
            below.fill(MaybeUninit::new(D::zero()));
        }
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

fn write_same<D: ConjugateValue>(
    destination: &mut [MaybeUninit<D>],
    source: &[D],
    copy: &OwnedCatCopy,
) {
    if copy.rows == 0 || copy.cols == 0 {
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
        #[cfg(test)]
        observe_writes(destination_start..destination_start + copy.rows);
        let cells = &mut destination[destination_start..destination_start + copy.rows];
        if !copy.conjugate && copy.source_row_stride == 1 {
            cells.write_copy_of_slice(&source[source_start..source_start + copy.rows]);
        } else {
            for (row, cell) in cells.iter_mut().enumerate() {
                let value = source[source_start + row * copy.source_row_stride];
                cell.write(value.maybe_conj(copy.conjugate));
            }
        }
    }
}

#[cfg(test)]
fn observe_writes(range: Range<usize>) {
    for index in range {
        crate::probe::observe_write(crate::probe::Writer::Cat, index);
    }
}

#[cfg(test)]
mod tests;
