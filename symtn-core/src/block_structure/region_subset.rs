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
pub trait RegionSubset: Copy + Send + Sync {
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

/// Every region at its canonical offset: a single-device payload.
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
    /// [`CoreError::OutOfBounds`] unless `starts` has one entry per region
    /// and every held region fits in `len`.
    pub fn new(
        regions: &'a [CoupledSectorRegion],
        starts: &'a [Option<usize>],
        len: usize,
    ) -> Result<Self, CoreError> {
        let fits = starts.len() == regions.len()
            && regions.iter().zip(starts).all(|(region, start)| {
                start.is_none_or(|start| {
                    start
                        .checked_add(region.range().len())
                        .is_some_and(|end| end <= len)
                })
            });
        if !fits {
            return Err(CoreError::OutOfBounds);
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
