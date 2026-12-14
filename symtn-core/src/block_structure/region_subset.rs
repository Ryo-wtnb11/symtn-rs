use super::*;

/// Which coupled-sector regions of a canonical layout a buffer holds, and
/// where each one starts in it.
///
/// A single-device payload holds every region at its canonical offset
/// ([`AllRegions`], zero-sized, so a body generic over this trait compiles
/// to the code it had before the trait existed). A part of a
/// mixed-residency payload holds some regions, compacted in region order
/// ([`PartRegions`]). A family body takes the subset as a type parameter,
/// skips the regions the buffer does not hold, and addresses the rest at
/// their offsets in the buffer.
///
/// Sealed: the trusted bodies rely on the invariants [`PartRegions::new`]
/// checks, so no other implementation exists.
#[doc(hidden)]
pub trait RegionSubset: sealed::Sealed + Copy + Send + Sync {
    /// Where canonical element `offset` of the region with coupled sector
    /// `coupled()` lives in the buffer, or `None` when the buffer does not
    /// hold that region (or the block has no coupled sector). `coupled` is
    /// evaluated only by a subset that needs it.
    fn locate_sector(
        &self,
        coupled: impl FnOnce() -> Option<SectorId>,
        offset: usize,
    ) -> Option<usize>;

    /// [`Self::locate_sector`] by the region's index in the layout's
    /// coupled-sector regions.
    fn locate_region(&self, region: usize, offset: usize) -> Option<usize>;

    /// The buffer's length, given the canonical layout's.
    fn len(&self, canonical_len: usize) -> usize;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::AllRegions {}
    impl Sealed for super::PartRegions<'_> {}
}

/// Every region at its canonical offset: a single-device payload.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AllRegions;

impl RegionSubset for AllRegions {
    #[inline]
    fn locate_sector(&self, _: impl FnOnce() -> Option<SectorId>, offset: usize) -> Option<usize> {
        Some(offset)
    }

    #[inline]
    fn locate_region(&self, _: usize, offset: usize) -> Option<usize> {
        Some(offset)
    }

    #[inline]
    fn len(&self, canonical_len: usize) -> usize {
        canonical_len
    }
}

/// Some regions of a canonical layout, each at its own start in a compacted
/// buffer: one part of a mixed-residency payload.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct PartRegions<'a> {
    regions: &'a [CoupledSectorRegion],
    starts: &'a [Option<usize>],
    len: usize,
}

impl<'a> PartRegions<'a> {
    /// `starts[i]` is the buffer offset of region `regions[i]`, or `None`
    /// when the buffer does not hold it; `len` is the buffer's length.
    ///
    /// # Errors
    ///
    /// One pass over the regions checks what [`RegionSubset::locate_sector`]'s
    /// binary search and the bodies' unchecked writes rely on:
    /// - [`CoreError::OutOfBounds`] unless `starts` has one entry per region
    ///   and every held region fits in `len`;
    /// - [`CoreError::UnsortedCoupledRegions`] unless the regions ascend
    ///   strictly by coupled sector;
    /// - [`CoreError::OverlappingBlockStorage`] unless the held regions are
    ///   compacted in region order without overlap (each starts at or after
    ///   the end of the previous held one).
    pub fn new(
        regions: &'a [CoupledSectorRegion],
        starts: &'a [Option<usize>],
        len: usize,
    ) -> Result<Self, CoreError> {
        if starts.len() != regions.len() {
            return Err(CoreError::OutOfBounds);
        }
        let mut previous: Option<(usize, usize)> = None;
        for (index, (region, start)) in regions.iter().zip(starts).enumerate() {
            if index > 0 && regions[index - 1].coupled() >= region.coupled() {
                return Err(CoreError::UnsortedCoupledRegions { region: index });
            }
            let Some(start) = *start else { continue };
            let end = start
                .checked_add(region.range().len())
                .filter(|&end| end <= len)
                .ok_or(CoreError::OutOfBounds)?;
            if let Some((first_block, previous_end)) = previous {
                if start < previous_end {
                    return Err(CoreError::OverlappingBlockStorage {
                        first_block,
                        second_block: index,
                        offset: start,
                    });
                }
            }
            previous = Some((index, end));
        }
        Ok(Self {
            regions,
            starts,
            len,
        })
    }
}

impl RegionSubset for PartRegions<'_> {
    fn locate_sector(
        &self,
        coupled: impl FnOnce() -> Option<SectorId>,
        offset: usize,
    ) -> Option<usize> {
        let region = self
            .regions
            .binary_search_by_key(&coupled()?, CoupledSectorRegion::coupled)
            .ok()?;
        self.locate_region(region, offset)
    }

    fn locate_region(&self, region: usize, offset: usize) -> Option<usize> {
        let start = (*self.starts.get(region)?)?;
        let canonical = self.regions[region].range().start;
        Some(start + offset.checked_sub(canonical)?)
    }

    fn len(&self, _: usize) -> usize {
        self.len
    }
}
