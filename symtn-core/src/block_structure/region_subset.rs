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
    /// Whether this is [`AllRegions`]: a body may then skip the work that
    /// only a part needs, at compile time.
    const ALL: bool;

    /// Where canonical element `offset`, inside the region of block `key`'s
    /// coupled sector, lives in the buffer; `None` when the buffer does not
    /// hold that region, `offset` lies outside it, or the key has no coupled
    /// sector. [`AllRegions`] ignores `key`.
    fn locate_block(&self, key: &BlockKey, offset: usize) -> Option<usize>;

    /// [`Self::locate_block`] by the region's index in the layout's
    /// coupled-sector regions.
    fn locate_region(&self, region: usize, offset: usize) -> Option<usize>;

    /// The buffer's length, given the canonical layout's.
    fn len(&self, canonical_len: usize) -> usize;

    /// The elements of the regions the subset holds, given the canonical
    /// layout's length: [`Self::len`] for a compact buffer, less when the
    /// buffer has gaps (a subset of a part's regions at the part's offsets).
    fn held_len(&self, canonical_len: usize) -> usize;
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
    const ALL: bool = true;

    #[inline]
    fn locate_block(&self, _: &BlockKey, offset: usize) -> Option<usize> {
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

    #[inline]
    fn held_len(&self, canonical_len: usize) -> usize {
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
    held: usize,
}

impl<'a> PartRegions<'a> {
    /// `starts[i]` is the buffer offset of region `regions[i]`, or `None`
    /// when the buffer does not hold it; `len` is the buffer's length.
    ///
    /// # Errors
    ///
    /// One pass over the regions checks what [`RegionSubset::locate_block`]'s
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
        let mut held = 0;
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
            held += region.range().len();
        }
        Ok(Self {
            regions,
            starts,
            len,
            held,
        })
    }
}

/// The starts of `device`'s part ([`PartRegions::new`]) and its length:
/// region `i` (on `devices[i]`) starts at the sum of the earlier regions on
/// the same device, so every part is compacted in region order.
#[doc(hidden)]
pub fn part_starts(
    regions: &[CoupledSectorRegion],
    devices: &[Device],
    device: Device,
) -> (Vec<Option<usize>>, usize) {
    let mut len = 0;
    let starts = regions
        .iter()
        .zip(devices)
        .map(|(region, &d)| {
            (d == device).then(|| {
                let start = len;
                len += region.range().len();
                start
            })
        })
        .collect();
    (starts, len)
}

impl RegionSubset for PartRegions<'_> {
    const ALL: bool = false;

    fn locate_block(&self, key: &BlockKey, offset: usize) -> Option<usize> {
        let BlockKey::FusionTree(key) = key else {
            return None;
        };
        let region = self
            .regions
            .binary_search_by_key(&key.coupled(), CoupledSectorRegion::coupled)
            .ok()?;
        self.locate_region(region, offset)
    }

    fn locate_region(&self, region: usize, offset: usize) -> Option<usize> {
        let start = (*self.starts.get(region)?)?;
        let range = self.regions[region].range();
        (range.start..range.end)
            .contains(&offset)
            .then(|| start + (offset - range.start))
    }

    fn len(&self, _: usize) -> usize {
        self.len
    }

    fn held_len(&self, _: usize) -> usize {
        self.held
    }
}
