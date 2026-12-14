//! Per-device restrictions of resident replay cores
//! ([`TreeTransformSubset`]), kept in the completed-transformer cache as
//! data derived from its transformers: one entry per (core, source and
//! destination residency, device), charged to that cache's byte budget and
//! cleared, bounded and reported with it.
//!
//! Reference: TensorKit `dc1e6b57` caches its device transformers apart
//! from, and derived from, the host ones
//! (`ext/TensorKitGPUArraysExt.jl:device_treetransposer`, `:391-404`); no
//! reference partitions one tensor's blocks over devices.
//!
//! The key is complete without any structure: the core identity fixes both
//! structures' contents (so their regions per split), and each region's
//! offset in its part follows from the devices by compaction in region
//! order. The identity is held strongly, so its address cannot be reused
//! while the key lives; the subset itself retains nothing of its parent. θ
//! is never keyed or stored: it is rebased per call.

use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use symtn_core::{BlockStructure, CoupledSectorRegion, Device};
use symtn_operations::TreeTransformSubset;

use super::{completed_transformers, TransformCacheKey, ENTRY_OVERHEAD_BYTES};
use crate::{OperationError, TensorTraceFusionStructure, TraceSubset, TreeTransformStructure};

/// One side of a tree transform over a mixed-residency payload: the split
/// of its coupled sectors and the device of each canonical coupled-sector
/// region, in region order.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct RegionDevices<'a> {
    pub nout: usize,
    pub devices: &'a [Device],
}

/// What a restriction restricts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Restricted {
    Transform,
    Trace,
}

/// The owned key of one cached restriction.
#[derive(Clone, Debug)]
pub(crate) struct SubsetKey {
    restricted: Restricted,
    core: Arc<()>,
    coefficient: TypeId,
    dst_nout: usize,
    dst: Box<[Device]>,
    src_nout: usize,
    src: Box<[Device]>,
    device: Device,
}

/// What equality and hashing read, borrowed: the owned key and the probe
/// reduce to it, so their hashes agree by construction.
#[derive(Eq, Hash, PartialEq)]
struct SubsetKeyParts<'a> {
    restricted: Restricted,
    core: usize,
    coefficient: TypeId,
    dst_nout: usize,
    dst: &'a [Device],
    src_nout: usize,
    src: &'a [Device],
    device: Device,
}

impl SubsetKey {
    fn parts(&self) -> SubsetKeyParts<'_> {
        SubsetKeyParts {
            restricted: self.restricted,
            core: Arc::as_ptr(&self.core) as usize,
            coefficient: self.coefficient,
            dst_nout: self.dst_nout,
            dst: &self.dst,
            src_nout: self.src_nout,
            src: &self.src,
            device: self.device,
        }
    }

    fn charged_bytes(&self) -> usize {
        core::mem::size_of::<Self>().saturating_add(
            (self.dst.len() + self.src.len()).saturating_mul(core::mem::size_of::<Device>()),
        )
    }
}

impl PartialEq for SubsetKey {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for SubsetKey {}

impl Hash for SubsetKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

struct SubsetProbe<'a>(SubsetKeyParts<'a>);

impl Hash for SubsetProbe<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl symtn_core::StructureCacheEquivalent<TransformCacheKey> for SubsetProbe<'_> {
    fn equivalent(&self, key: &TransformCacheKey) -> bool {
        matches!(key, TransformCacheKey::Subset(key) if key.parts() == self.0)
    }
}

/// The canonical regions of `structure` split at `side.nout`, checked
/// against the side's device list.
fn regions_of(
    structure: &BlockStructure,
    side: RegionDevices<'_>,
) -> Result<Arc<[CoupledSectorRegion]>, OperationError> {
    let regions =
        structure
            .coupled_sector_regions(side.nout)?
            .ok_or(OperationError::InvalidArgument {
                message: "a partitioned tree transform needs canonical coupled-sector layouts",
            })?;
    if regions.len() != side.devices.len() {
        return Err(OperationError::InvalidArgument {
            message: "a partitioned tree transform needs one device per coupled-sector region",
        });
    }
    Ok(regions)
}

/// Each region's offset in `device`'s part (compacted in region order) and
/// that part's length.
pub(crate) fn part_starts(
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

/// `transform` restricted to `device` ([`TreeTransformStructure::restrict`])
/// for a destination and a source laid out as `dst` and `src` describe,
/// from the completed-transformer cache: a warm call is one lookup that
/// allocates nothing.
///
/// A miss restricts and publishes the result when the parent core is
/// resident in the cache ([`TreeTransformStructure::is_cached`]), charged as the subset's
/// [`TreeTransformSubset::charged_bytes`] plus its key; a build that
/// straddles a cache reset, or one heavier than the cache admits, is
/// returned unpublished.
///
/// # Errors
///
/// `InvalidArgument` when a bound structure is not a canonical
/// coupled-sector layout at its side's split or a device list does not
/// have one entry per region; the errors of
/// [`TreeTransformStructure::restrict`].
#[doc(hidden)]
pub fn tree_transform_subset<T>(
    transform: &TreeTransformStructure<T>,
    dst: RegionDevices<'_>,
    src: RegionDevices<'_>,
    device: Device,
) -> Result<Arc<TreeTransformSubset<T>>, OperationError>
where
    T: Copy + Send + Sync + 'static,
{
    cached_subset(
        Restricted::Transform,
        transform.identity_marker(),
        TypeId::of::<T>(),
        transform.is_cached(),
        [transform.dst_structure(), transform.src_structure()],
        dst,
        src,
        device,
        |dst_regions, dst_starts, dst_len, src_regions, src_starts, src_len| {
            let subset = transform.restrict(
                dst_regions,
                dst_starts,
                dst_len,
                src_regions,
                src_starts,
                src_len,
            )?;
            let bytes = subset.charged_bytes();
            Ok((subset, bytes))
        },
    )
}

/// [`tree_transform_subset`] for a compiled trace
/// ([`TensorTraceFusionStructure::restrict`]): the same key rules, under
/// the trace core's identity.
///
/// # Errors
///
/// Those of [`tree_transform_subset`], and of
/// [`TensorTraceFusionStructure::restrict`].
#[doc(hidden)]
pub fn trace_subset<C>(
    trace: &TensorTraceFusionStructure<C>,
    dst: RegionDevices<'_>,
    src: RegionDevices<'_>,
    device: Device,
) -> Result<Arc<TraceSubset<C>>, OperationError>
where
    C: Clone + std::fmt::Debug + Send + Sync + 'static,
{
    cached_subset(
        Restricted::Trace,
        trace.identity_marker(),
        TypeId::of::<C>(),
        trace.is_cached(),
        [trace.dst_structure(), trace.src_structure()],
        dst,
        src,
        device,
        |dst_regions, dst_starts, _, src_regions, src_starts, _| {
            let subset = trace.restrict(dst_regions, dst_starts, src_regions, src_starts)?;
            let bytes = subset.charged_bytes();
            Ok((subset, bytes))
        },
    )
}

/// The cached restriction of the core `identity` (resident when
/// `published`) built by `restrict` from both sides' region tables, under
/// one key per (what is restricted, core, coefficient type, both sides'
/// split and devices, device).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cached_subset<V: Send + Sync + 'static>(
    restricted: Restricted,
    identity: &Arc<()>,
    coefficient: TypeId,
    published: bool,
    [dst_structure, src_structure]: [&Arc<BlockStructure>; 2],
    dst: RegionDevices<'_>,
    src: RegionDevices<'_>,
    device: Device,
    restrict: impl FnOnce(
        &[CoupledSectorRegion],
        &[Option<usize>],
        usize,
        &[CoupledSectorRegion],
        &[Option<usize>],
        usize,
    ) -> Result<(V, usize), OperationError>,
) -> Result<Arc<V>, OperationError> {
    let epoch = symtn_core::core_reset_epoch();
    let probe = SubsetProbe(SubsetKeyParts {
        restricted,
        core: Arc::as_ptr(identity) as usize,
        coefficient,
        dst_nout: dst.nout,
        dst: dst.devices,
        src_nout: src.nout,
        src: src.devices,
        device,
    });
    if let Some(entry) = completed_transformers().get(&probe) {
        return Ok(downcast(entry));
    }
    let dst_regions = regions_of(dst_structure, dst)?;
    let src_regions = regions_of(src_structure, src)?;
    let (dst_starts, dst_len) = part_starts(&dst_regions, dst.devices, device);
    let (src_starts, src_len) = part_starts(&src_regions, src.devices, device);
    let (subset, charge) = restrict(
        &dst_regions,
        &dst_starts,
        dst_len,
        &src_regions,
        &src_starts,
        src_len,
    )?;
    let subset = Arc::new(subset);
    // A refused or unpublished parent gets a new identity on every call, so
    // a subset keyed on it could never be hit and would only evict live
    // entries.
    if !published {
        return Ok(subset);
    }
    let key = SubsetKey {
        restricted,
        core: Arc::clone(identity),
        coefficient,
        dst_nout: dst.nout,
        dst: dst.devices.into(),
        src_nout: src.nout,
        src: src.devices.into(),
        device,
    };
    let bytes = key
        .charged_bytes()
        .saturating_add(ENTRY_OVERHEAD_BYTES)
        .saturating_add(charge) as u64;
    let (resident, admitted) = completed_transformers().publish(
        &TransformCacheKey::Subset(key),
        Arc::clone(&subset) as Arc<super::ErasedEntry>,
        bytes,
        epoch,
    );
    Ok(if admitted { downcast(resident) } else { subset })
}

fn downcast<V: Send + Sync + 'static>(entry: Arc<super::ErasedEntry>) -> Arc<V> {
    entry
        .downcast::<V>()
        .unwrap_or_else(|_| unreachable!("the subset key's TypeId fixes the entry type"))
}
