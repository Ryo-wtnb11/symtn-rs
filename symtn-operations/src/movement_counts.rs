//! Structural movement counts. Coefficients and payload values never enter them.
//! Estimates saturate so metadata-only structures keep replay's validation limits.

use crate::{OperationError, TreeTransformLayoutTable};

// Structural classes: real-map contiguous/strided, inactive contiguous/strided.
pub(crate) const CLASSES: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Point {
    pub runs: usize,
    pub elements: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub items: u64,
    pub runs: u64,
    pub elements: u64,
}

impl Counts {
    pub(crate) fn add(self, rhs: Self) -> Result<Self, OperationError> {
        Ok(Self {
            items: add(self.items, rhs.items)?,
            runs: add(self.runs, rhs.runs)?,
            elements: add(self.elements, rhs.elements)?,
        })
    }
}

fn add(a: u64, b: u64) -> Result<u64, OperationError> {
    Ok(a.saturating_add(b))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    pub counts: [Counts; CLASSES],
    /// Payload elements touched, source and destination included.
    pub working_set: u64,
    pub traffic: u64,
    pub destination_reads: u64,
    // Per-buffer address envelopes: exact when coalesced, otherwise upper bounds.
    extents: [Option<(isize, isize)>; 4],
}

impl Summary {
    pub(crate) fn push(&mut self, class: usize, point: Point) -> Result<Counts, OperationError> {
        let count = Counts {
            items: 1,
            runs: u64::try_from(point.runs).unwrap_or(u64::MAX),
            elements: u64::try_from(point.elements).unwrap_or(u64::MAX),
        };
        self.counts[class] = self.counts[class].add(count)?;
        let touched = count.elements.saturating_mul([2, 2, 1, 1][class]);
        self.traffic = add(self.traffic, touched)?;
        Ok(count)
    }

    pub(crate) fn finish(&mut self) -> Result<(), OperationError> {
        self.working_set = self
            .extents
            .iter()
            .flatten()
            .try_fold(0, |sum, &(lo, hi)| {
                let span = u64::try_from(hi as i128 - lo as i128 + 1).unwrap_or(u64::MAX);
                add(sum, span)
            })?;
        Ok(())
    }

    /// Stack-only aggregation of several phases' summaries.
    pub(crate) fn totals<'a>(
        summaries: impl IntoIterator<Item = &'a Self>,
    ) -> Result<Self, OperationError> {
        let mut result = Self::default();
        for summary in summaries {
            result.add_totals(summary)?;
        }
        result.finish()?;
        Ok(result)
    }

    pub(crate) fn add_totals(&mut self, rhs: &Self) -> Result<(), OperationError> {
        for (count, &other) in self.counts.iter_mut().zip(&rhs.counts) {
            *count = count.add(other)?;
        }
        self.traffic = add(self.traffic, rhs.traffic)?;
        self.destination_reads = add(self.destination_reads, rhs.destination_reads)?;
        for (buffer, extent) in rhs.extents.iter().enumerate() {
            if let Some((lo, hi)) = *extent {
                self.touch((buffer as u8, lo, hi));
            }
        }
        Ok(())
    }

    pub(crate) fn logical_traffic(&self, read_destination: bool) -> u64 {
        self.traffic
            .saturating_add(u64::from(read_destination) * self.destination_reads)
    }

    pub(crate) fn add_role(
        &mut self,
        layouts: &TreeTransformLayoutTable,
        layout: usize,
        inactive: bool,
        dst: (u8, isize, isize),
        src: (u8, isize, isize),
    ) -> Result<(usize, Counts), OperationError> {
        let (class, point) = role(layouts, layout, inactive)?;
        if point.elements == 0 {
            return Ok((class, Counts::default()));
        }
        let count = self.push(class, point)?;
        if dst.0 == 1 {
            self.destination_reads = add(self.destination_reads, count.elements)?;
        }
        self.touch(dst);
        if !inactive {
            self.touch(src);
        }
        Ok((class, count))
    }

    fn touch(&mut self, (buffer, lo, hi): (u8, isize, isize)) {
        let extent = &mut self.extents[buffer as usize];
        *extent = Some(match *extent {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    }
}

pub(crate) fn role(
    layouts: &TreeTransformLayoutTable,
    layout: usize,
    inactive: bool,
) -> Result<(usize, Point), OperationError> {
    let elements = layouts.entry(layout).element_count;
    let (inner, strided) = if inactive {
        let (dims, strides) = layouts.inactive_role(layout)?;
        (dims[0], strides[0] != 1)
    } else {
        let role = layouts.role(layout)?;
        (
            role.dims()[0],
            role.dst_strides()[0] != 1 || role.src_strides()[0] != 1,
        )
    };
    Ok((
        2 * usize::from(inactive) + usize::from(strided),
        Point {
            runs: elements.checked_div(inner).unwrap_or(0),
            elements,
        },
    ))
}

#[cfg(test)]
mod tests;
