//! Structure-cache readings shared by the allocation tests.

#![allow(dead_code)]

/// Structure-cache misses so far, over every kind.
pub fn structure_misses() -> u64 {
    symtn_core::StructureCacheKind::ALL
        .into_iter()
        .map(|kind| symtn_core::structure_cache_info(kind).misses())
        .sum()
}
