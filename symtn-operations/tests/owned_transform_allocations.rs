use std::sync::Arc;

use symtn_core::BlockStructure;
use symtn_dense::DefaultDenseExecutor;
use symtn_operations::{
    try_tree_transform_structure_overwrite_owned_raw, TreeTransformBlockSpec,
    TreeTransformStructure, TreeTransformWorkspace,
};

use crate::block_structures::single_block_structure;
use crate::counting_alloc;

fn canonical_structure() -> Arc<BlockStructure> {
    Arc::new(single_block_structure(8, 8, 0))
}

#[test]
fn warm_owned_transform_allocates_only_the_output_payload() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // What: after plan/region caches are warm, the uninitialized writer makes
    // one allocation for the returned Vec and no pre-zero scratch allocation.
    let structure = canonical_structure();
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[TreeTransformBlockSpec::single(0, 0, 1.0)],
    )
    .unwrap();
    let source = vec![2.0; 64];
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let warm = try_tree_transform_structure_overwrite_owned_raw(
        engine,
        &mut dense,
        &mut workspace,
        &transform,
        &structure,
        &structure,
        1,
        &source,
        1.0,
        None,
    )
    .unwrap()
    .unwrap();
    drop(warm);
    counting_alloc::start();
    let output = try_tree_transform_structure_overwrite_owned_raw(
        engine,
        &mut dense,
        &mut workspace,
        &transform,
        &structure,
        &structure,
        1,
        &source,
        1.0,
        None,
    )
    .unwrap()
    .unwrap();
    let allocs = counting_alloc::stop();

    assert_eq!(allocs.calls, 1);
    assert_eq!(output, source);
}
