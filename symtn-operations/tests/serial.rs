//! Global-state and allocation tests each take the shared serial guard first.

#[path = "../../tests/support/block_structures.rs"]
mod block_structures;
#[path = "../../tests/support/counting_alloc.rs"]
mod counting_alloc;
#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

mod owned_cat_allocations;
mod owned_trace_allocations;
mod owned_transform_allocations;
mod raw_combine_allocations;
mod task_view_admission_allocations;
mod tree_transform_compile_allocations;
