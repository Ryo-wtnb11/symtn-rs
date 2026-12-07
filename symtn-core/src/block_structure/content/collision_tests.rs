use super::*;

#[test]
fn sector_charge_recomputes_cloned_capacity_without_changing_equality() {
    let mut sector = SectorStructure::dense(2);
    sector.blocks.reserve(17);
    assert!(sector.charged_heap_bytes.get().is_none());
    let original = sector.charged_heap_bytes();
    assert_eq!(sector.charged_heap_bytes.get(), Some(&original));
    let cloned = sector.clone();
    assert_eq!(sector, cloned);
    assert!(cloned.charged_heap_bytes.get().is_none());
    assert!(cloned.blocks.capacity() < sector.blocks.capacity());
    let copied = cloned.charged_heap_bytes();
    assert!(copied < original);
    assert_eq!(copied, cloned.count_heap_bytes());
    assert_eq!(original, sector.charged_heap_bytes());
    assert_eq!(sector, cloned);
}

#[test]
fn unequal_content_with_equal_semantic_hash_remains_distinct() {
    let left = BlockStructure::packed_column_major(2, [vec![2, 3]]).unwrap();
    let right = BlockStructure::packed_column_major(2, [vec![3, 2]]).unwrap();
    let left = left.content_key();
    let mut right = (*right.content_key()).clone();
    right.semantic_hash = left.semantic_hash;
    assert_ne!(left.as_ref(), &right);
    // The sector charge memo is excluded from semantic equality and hashing.
    #[allow(clippy::mutable_key_type)]
    let mut map = rustc_hash::FxHashMap::default();
    map.insert((*left).clone(), 1);
    map.insert(right.clone(), 2);
    assert_eq!(map.len(), 2);
    assert_eq!(map[left.as_ref()], 1);
    assert_eq!(map[&right], 2);
}
