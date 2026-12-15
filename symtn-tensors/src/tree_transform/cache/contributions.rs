//! The region-pair contribution table of resident replay cores
//! ([`RegionContributions`]), kept in the completed-transformer cache as
//! data derived from its transformers, like the restrictions
//! ([`super::subset`]): charged to that cache's byte budget and cleared,
//! bounded and reported with it. A mixed-residency result that follows its
//! data reads the table instead of walking the core's layout entries.
//!
//! The key is complete without any structure or device: the core identity
//! fixes the blocks, the layout entries and both bound structures' contents,
//! so their canonical regions at the two keyed splits; devices are applied
//! per call ([`symtn_operations::follow_data`]). The identity is held
//! strongly, so its address cannot be reused while the key lives.

use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use symtn_core::{BlockStructure, CoupledSectorRegion};
use symtn_operations::RegionContributions;

use super::{completed_transformers, TransformCacheKey, ENTRY_OVERHEAD_BYTES};
use crate::{OperationError, TreeTransformStructure};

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

fn regions(
    structure: &BlockStructure,
    nout: usize,
) -> Result<Arc<[CoupledSectorRegion]>, OperationError> {
    structure
        .coupled_sector_regions(nout)?
        .ok_or(OperationError::InvalidArgument {
            message: "a partitioned tree transform needs canonical coupled-sector layouts",
        })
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
    let epoch = symtn_core::core_reset_epoch();
    let identity = transform.identity_marker();
    let parts = ContributionKeyParts {
        core: Arc::as_ptr(identity) as usize,
        coefficient: TypeId::of::<T>(),
        dst_nout,
        src_nout,
    };
    if let Some(entry) = completed_transformers().get(&ContributionProbe(parts)) {
        return Ok(downcast(entry));
    }
    let table = Arc::new(transform.region_contributions(
        &regions(transform.dst_structure(), dst_nout)?,
        &regions(transform.src_structure(), src_nout)?,
    )?);
    // A refused or unpublished parent gets a new identity on every call, so
    // a table keyed on it could never be hit and would only evict live
    // entries.
    if !transform.is_cached() {
        return Ok(table);
    }
    let key = ContributionKey {
        core: Arc::clone(identity),
        coefficient: TypeId::of::<T>(),
        dst_nout,
        src_nout,
    };
    let (resident, admitted) = completed_transformers().publish(
        &TransformCacheKey::Contributions(key),
        Arc::clone(&table) as Arc<super::ErasedEntry>,
        charged_bytes(&table),
        epoch,
    );
    Ok(if admitted { downcast(resident) } else { table })
}

/// One entry's charge: its key, the entry overhead and the table.
fn charged_bytes(table: &RegionContributions) -> u64 {
    core::mem::size_of::<ContributionKey>()
        .saturating_add(ENTRY_OVERHEAD_BYTES)
        .saturating_add(table.charged_bytes()) as u64
}

fn downcast(entry: Arc<super::ErasedEntry>) -> Arc<RegionContributions> {
    entry
        .downcast::<RegionContributions>()
        .unwrap_or_else(|_| unreachable!("a contribution key holds a contribution table"))
}

#[cfg(test)]
#[path = "contributions_tests.rs"]
mod tests;
