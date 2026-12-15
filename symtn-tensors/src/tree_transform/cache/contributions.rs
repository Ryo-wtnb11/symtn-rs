//! The region-pair contribution table of resident replay cores and
//! compiled traces ([`RegionContributions`]), kept in the
//! completed-transformer cache as data derived from its entries, like the
//! restrictions ([`super::subset`]): charged to that cache's byte budget and
//! cleared, bounded and reported with it. A mixed-residency result that
//! follows its data reads the table instead of walking the core's layout
//! entries or the trace's terms.
//!
//! The key is complete without any structure or device. A table is a
//! function of the core's block pairs (a transform's blocks and layout
//! entries, a trace's terms), of both bound structures' contents (their
//! block offsets and element counts) and of the canonical regions those
//! contents have at the two splits. The core identity fixes the block
//! pairs; it also fixes both structures' contents, since a core is only
//! ever bound to the structures its cache key's content ids name; the
//! splits are keyed; devices are applied per call
//! ([`symtn_operations::follow_data`]). Transform and trace cores share the
//! key: each identity is its own allocation, held strongly by the key, so
//! its address cannot be reused while the key lives and a transform and a
//! trace never share one.

use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use symtn_operations::RegionContributions;

use super::{canonical_regions, derived_entry, TransformCacheKey, NON_CANONICAL_TRANSFORM};
use crate::{OperationError, TensorTraceFusionStructure, TreeTransformStructure};

/// The owned key of one cached contribution table.
#[derive(Clone, Debug)]
pub(crate) struct ContributionKey {
    core: Arc<()>,
    coefficient: TypeId,
    dst_nout: usize,
    src_nout: usize,
}

/// What equality and hashing read: the owned key and the probe reduce to
/// it, so their hashes agree by construction.
#[derive(Eq, Hash, PartialEq)]
struct ContributionKeyParts {
    core: usize,
    coefficient: TypeId,
    dst_nout: usize,
    src_nout: usize,
}

impl ContributionKey {
    fn parts(&self) -> ContributionKeyParts {
        ContributionKeyParts {
            core: Arc::as_ptr(&self.core) as usize,
            coefficient: self.coefficient,
            dst_nout: self.dst_nout,
            src_nout: self.src_nout,
        }
    }
}

impl PartialEq for ContributionKey {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for ContributionKey {}

impl Hash for ContributionKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

struct ContributionProbe(ContributionKeyParts);

impl Hash for ContributionProbe {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl symtn_core::StructureCacheEquivalent<TransformCacheKey> for ContributionProbe {
    fn equivalent(&self, key: &TransformCacheKey) -> bool {
        matches!(key, TransformCacheKey::Contributions(key) if key.parts() == self.0)
    }
}

/// The [`RegionContributions`] of `transform` with its destination split
/// at `dst_nout` and its source at `src_nout`, from the completed-transformer
/// cache: a warm call is one lookup that visits no layout entry and
/// allocates nothing.
///
/// A miss builds the table ([`TreeTransformStructure::region_contributions`])
/// and publishes it when the parent core is resident
/// ([`TreeTransformStructure::is_cached`]), charged as the key, the entry
/// overhead and [`RegionContributions::charged_bytes`]; a build that
/// straddles a cache reset, or one heavier than the cache admits, is
/// returned unpublished.
///
/// # Errors
///
/// `InvalidArgument` when a bound structure is not a canonical
/// coupled-sector layout at its split; the errors of
/// [`TreeTransformStructure::region_contributions`].
#[doc(hidden)]
pub fn tree_transform_contributions<T>(
    transform: &TreeTransformStructure<T>,
    dst_nout: usize,
    src_nout: usize,
) -> Result<Arc<RegionContributions>, OperationError>
where
    T: Copy + Send + Sync + 'static,
{
    cached_contributions(
        transform.identity_marker(),
        TypeId::of::<T>(),
        transform.is_cached(),
        dst_nout,
        src_nout,
        || {
            transform.region_contributions(
                &canonical_regions(transform.dst_structure(), dst_nout, NON_CANONICAL_TRANSFORM)?,
                &canonical_regions(transform.src_structure(), src_nout, NON_CANONICAL_TRANSFORM)?,
            )
        },
    )
}

/// [`tree_transform_contributions`] for a compiled trace: the same key
/// rules, under the trace core's identity, so a warm call visits no term.
///
/// # Errors
///
/// `InvalidArgument` when a bound structure is not a canonical
/// coupled-sector layout at its split or a non-empty block lies outside the
/// regions; `ElementCountOverflow` when a region index exceeds `u32` or a
/// pair's elements overflow `usize`.
#[doc(hidden)]
pub fn trace_contributions<C>(
    trace: &TensorTraceFusionStructure<C>,
    dst_nout: usize,
    src_nout: usize,
) -> Result<Arc<RegionContributions>, OperationError>
where
    C: Clone + Send + Sync + 'static,
{
    cached_contributions(
        trace.identity_marker(),
        TypeId::of::<C>(),
        trace.is_cached(),
        dst_nout,
        src_nout,
        || {
            trace.region_contributions(
                &canonical_regions(trace.dst_structure(), dst_nout, NON_CANONICAL_TRANSFORM)?,
                &canonical_regions(trace.src_structure(), src_nout, NON_CANONICAL_TRANSFORM)?,
            )
        },
    )
}

/// The cached table of the core `identity` (resident when `published`)
/// built by `build`, under one key per (core, coefficient type, both
/// splits).
fn cached_contributions(
    identity: &Arc<()>,
    coefficient: TypeId,
    published: bool,
    dst_nout: usize,
    src_nout: usize,
    build: impl FnOnce() -> Result<RegionContributions, OperationError>,
) -> Result<Arc<RegionContributions>, OperationError> {
    let probe = ContributionProbe(ContributionKeyParts {
        core: Arc::as_ptr(identity) as usize,
        coefficient,
        dst_nout,
        src_nout,
    });
    let key = || {
        let key = ContributionKey {
            core: Arc::clone(identity),
            coefficient,
            dst_nout,
            src_nout,
        };
        (
            TransformCacheKey::Contributions(key),
            core::mem::size_of::<ContributionKey>(),
        )
    };
    derived_entry(&probe, published, key, || {
        let table = build()?;
        let charge = table.charged_bytes();
        Ok((table, charge))
    })
}

#[cfg(test)]
#[path = "contributions_tests.rs"]
mod tests;
