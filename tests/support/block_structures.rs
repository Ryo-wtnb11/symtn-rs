//! Block-structure fixtures shared by the `symtn-operations` in-crate tests
//! and its integration tests.
//!
//! Included with `#[path = ".../tests/support/block_structures.rs"] mod block_structures;`
//! beside a `sector_types` alias for `symtn_core`.

#![allow(dead_code)]

use crate::sector_types::{BlockKey, BlockSpec, BlockStructure, FusionTreePairKey};

/// A rank-2 structure of one column-major `rows` x `cols` block at `offset`.
pub fn single_block_structure(rows: usize, cols: usize, offset: usize) -> BlockStructure {
    let key = BlockKey::from(
        FusionTreePairKey::try_pair_from_sector_ids([1], [1], 1, [false], [false], [], [], [], [])
            .unwrap(),
    );
    BlockStructure::from_blocks_with_rank(
        2,
        vec![BlockSpec::with_key(key, vec![rows, cols], vec![1, rows], offset).unwrap()],
    )
    .unwrap()
}
