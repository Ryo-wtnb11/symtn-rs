//! The caller's CUDA engine owns the device state of eager operations
//! ([`symtn::scratch`]): prepared tree-transform structures with their
//! uploaded coefficients, the scalar templates, the transform workspaces and
//! the contraction scratch.
//!
//! Each test pins one ownership contract on a real device: a repeated eager
//! call on the same engine uploads nothing and allocates only its owned
//! output, state beyond the
//! engine's store limit is dropped and stays correct, `trim` resets it, and
//! two engines on one device never share it. The fixtures are SU(2) with
//! recoupling, so every transform has a coefficient vector and Multi blocks.
//!
//! `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test serial cuda_engine_state:: -- --ignored --test-threads=1`.
#![cfg(feature = "cuda")]

use std::num::NonZeroUsize;

use symtn::expert::{cuda_transfer_stats, CudaTransferStats};
use symtn::{ContractSpec, CpuEngine, CudaEngine, StackedTensorMap, TensorMap};
use tenferro_runtime::{ExecutionEngine, ExtensionCacheSelector};

use crate::legs::su2_leg_2_2_1;

type Su2 = symtn::sector::LieGroupFusionRule<symtn::sector::MultiplicityFreeAdmissionMode>;
type Device = symtn::CudaStorage<f64>;

/// `(h2d_calls, h2d_bytes, device_allocs)` accrued by `body`.
fn uploads<T>(body: impl FnOnce() -> T) -> (T, [u64; 3]) {
    let before: CudaTransferStats = cuda_transfer_stats();
    let value = body();
    let after = cuda_transfer_stats();
    (
        value,
        [
            after.h2d_calls - before.h2d_calls,
            after.h2d_bytes - before.h2d_bytes,
            after.device_allocs - before.device_allocs,
        ],
    )
}

/// What an eager call costs when its owned output is its only device state:
/// one zeroed device allocation, no upload.
const OUTPUT_ONLY: [u64; 3] = [0, 0, 1];

fn bits(tensor: &TensorMap<Su2, f64, Device>) -> Vec<u64> {
    let host = tensor.place(&mut symtn::CpuEngine::serial()).unwrap();
    host.dense_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

fn fill(_: &symtn::BlockFusionTrees<impl std::fmt::Debug>, idx: &[usize]) -> f64 {
    idx.iter().enumerate().fold(0.37, |value, (axis, &index)| {
        value * 1.7 + (index as f64 + 1.0) * (axis as f64 + 2.0)
    })
}

fn su2_tensor(engine: &mut CpuEngine, salt: f64) -> TensorMap<Su2, f64> {
    let v = su2_leg_2_2_1();
    TensorMap::from_subblock_fn(engine, [&v, &v], [&v, &v], |trees, idx| {
        fill(trees, idx) + salt
    })
    .unwrap()
}

/// The eager transform under test: an SU(2) permute that recouples.
fn permute(
    cuda: &mut CudaEngine,
    tensor: &TensorMap<Su2, f64, Device>,
) -> TensorMap<Su2, f64, Device> {
    tensor.permute(cuda, &[1, 2], &[3, 0]).unwrap()
}

/// The eager contraction under test: a codomain leg of `lhs` against a domain
/// leg of `rhs`, with the free legs interleaved, so both operands and the
/// output need a transform.
const CONTRACT: ContractSpec<'static> = ContractSpec::new(&[1], &[2], &[3, 0, 1], &[5, 2, 4]);

fn contract(
    cuda: &mut CudaEngine,
    lhs: &TensorMap<Su2, f64, Device>,
    rhs: &TensorMap<Su2, f64, Device>,
) -> TensorMap<Su2, f64, Device> {
    lhs.contract(cuda, rhs, CONTRACT).unwrap()
}

fn set_byte_limit(cuda: &mut CudaEngine, bytes: usize) {
    let mut store = cuda.take_extension_caches();
    store.set_limits(
        store
            .limits()
            .with_max_retained_bytes(NonZeroUsize::new(bytes).unwrap()),
    );
    cuda.restore_extension_caches(store);
}

/// Every entry of the engine's store, symtn's and any other owner's: what a
/// check-in is admitted against.
fn store_bytes(cuda: &mut CudaEngine) -> usize {
    let store = cuda.take_extension_caches();
    let bytes = store.stats(ExtensionCacheSelector::All).retained_bytes;
    cuda.restore_extension_caches(store);
    bytes
}

/// symtn's slots in an engine's store. A slot's cache name is its value's
/// type name, which is internal: a renamed type reads as absent, and the
/// tests that use these assert presence first.
const FAMILY: &str = "symtn.host-scratch.v1";
const CACHE_SLOT: &str = "symtn::engine_lease::cuda::CudaEngineCache";
const SCRATCH_SLOT: &str = "symtn::engine_lease::cuda::CudaEngineScratch";
/// The Host staging context an eager transform leases around its device
/// replay; on a CUDA engine it is kept in the same store.
const HOST_SLOT: &str = "alloc::boxed::Box<symtn::engine_lease::leases::ContextLease>";

/// `(entries, retained bytes)` of one symtn slot.
fn slot(cuda: &mut CudaEngine, cache_name: &'static str) -> (usize, usize) {
    let store = cuda.take_extension_caches();
    let stats = store.stats(ExtensionCacheSelector::Cache {
        family_id: FAMILY,
        cache_name,
    });
    cuda.restore_extension_caches(store);
    (stats.entries, stats.retained_bytes)
}

fn report(cuda: &mut CudaEngine, when: &str) {
    println!(
        "{when}: store {} symtn {} cache {:?} scratch {:?} host {:?}",
        store_bytes(cuda),
        symtn::scratch::engine_stats(cuda).retained_bytes,
        slot(cuda, CACHE_SLOT),
        slot(cuda, SCRATCH_SLOT),
        slot(cuda, HOST_SLOT),
    );
}

fn engine() -> CudaEngine {
    crate::common::cuda_engine()
}

/// The engine owner makes the device transfer contract hold across eager
/// transforms: the second permute on one engine uploads nothing and
/// allocates only its output.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_warm_eager_transform_allocates_only_its_output() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let cuda = &mut engine();
    let source = su2_tensor(host, 0.0).place(cuda).unwrap();

    let (cold, cold_cost) = uploads(|| permute(cuda, &source));
    assert!(
        cold_cost[1] > 0,
        "the cold call uploads coefficients: {cold_cost:?}"
    );
    let (warm, warm_cost) = uploads(|| permute(cuda, &source));
    assert_eq!(
        warm_cost, OUTPUT_ONLY,
        "(h2d_calls, h2d_bytes, device_allocs)"
    );
    assert_eq!(bits(&warm), bits(&cold));
}

/// Transformed operands, core scratch, coefficients and templates are
/// reused across eager contractions on one engine.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_warm_eager_contraction_allocates_only_its_output() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let cuda = &mut engine();
    let lhs = su2_tensor(host, 0.0).place(cuda).unwrap();
    let rhs = su2_tensor(host, 0.5).place(cuda).unwrap();

    let (cold, cold_cost) = uploads(|| contract(cuda, &lhs, &rhs));
    assert!(
        cold_cost[0] > 0 && cold_cost[2] > OUTPUT_ONLY[2],
        "the cold call uploads coefficients and allocates scratch: {cold_cost:?}"
    );
    let (warm, warm_cost) = uploads(|| contract(cuda, &lhs, &rhs));
    assert_eq!(
        warm_cost, OUTPUT_ONLY,
        "(h2d_calls, h2d_bytes, device_allocs)"
    );
    assert_eq!(bits(&warm), bits(&cold));
}

/// State that does not fit the engine's store limit is dropped, never
/// kept past the bound, and the results do not change. With room for the
/// structure-derived cache but not the scratch, the cache stays warm while
/// the scratch is dropped.
#[test]
#[ignore = "requires a real CUDA device"]
fn state_over_the_store_limit_is_dropped_and_stays_correct() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let unbounded = &mut engine();
    let tensor = su2_tensor(host, 0.0);
    let source = tensor.place(unbounded).unwrap();
    let reference = bits(&permute(unbounded, &source));
    assert!(
        symtn::scratch::engine_stats(unbounded).retained_bytes > 0,
        "the unbounded engine keeps its state"
    );

    // Nothing fits: every call is cold.
    let starved = &mut engine();
    set_byte_limit(starved, 1);
    let source = tensor.place(starved).unwrap();
    let (first, first_cost) = uploads(|| permute(starved, &source));
    assert!(symtn::scratch::engine_stats(starved).retained_bytes <= 1);
    let (again, again_cost) = uploads(|| permute(starved, &source));
    assert!(symtn::scratch::engine_stats(starved).retained_bytes <= 1);
    assert_eq!(again_cost, first_cost, "a starved engine stays cold");
    assert_eq!(bits(&first), reference);
    assert_eq!(bits(&again), reference);

    // Room for the cache but not the scratch next to it. A check-in is
    // admitted against every entry of the engine's store, tenferro's own
    // included. The transform leases its Host staging context around the
    // device call, so that slot is checked out (and, after a trim, absent)
    // while the device slots are checked in, and is checked in last. The
    // limit is therefore read off this engine after one warm call: the whole
    // store less the Host slot, less one byte. The trim removes symtn's
    // slots only.
    let partial = &mut engine();
    let source = tensor.place(partial).unwrap();
    permute(partial, &source);
    report(partial, "warm");
    let (cache, scratch, host) = (
        slot(partial, CACHE_SLOT),
        slot(partial, SCRATCH_SLOT),
        slot(partial, HOST_SLOT),
    );
    assert!(
        cache.0 == 1 && scratch.0 == 1,
        "both device slots are kept: cache {cache:?} scratch {scratch:?}"
    );
    let ours = symtn::scratch::engine_stats(partial).retained_bytes;
    let whole = store_bytes(partial);
    let limit = whole - host.1 - 1;
    symtn::scratch::trim(partial);
    assert_eq!(
        store_bytes(partial),
        whole - ours,
        "trim keeps foreign entries"
    );
    set_byte_limit(partial, limit);
    println!("limit {limit}");
    let (first, first_cost) = uploads(|| permute(partial, &source));
    report(partial, "after the cold call");
    // A later device call of the same operation may check in an empty
    // scratch slot, charged only its fixed size, so compare bytes.
    assert_eq!(slot(partial, CACHE_SLOT), cache, "the cache is kept");
    assert!(
        slot(partial, SCRATCH_SLOT).1 < scratch.1,
        "the scratch is dropped"
    );
    let kept = symtn::scratch::engine_stats(partial).retained_bytes;
    assert!(0 < kept && kept <= limit, "kept {kept} of limit {limit}");
    let (again, again_cost) = uploads(|| permute(partial, &source));
    assert!(symtn::scratch::engine_stats(partial).retained_bytes <= limit);
    // This permute's recoupling blocks are recoupled in the move kernel, so
    // its transform needs no device workspace: with the cache kept, the call
    // after the scratch was dropped uploads nothing and allocates only its
    // output. (A dropped pack/scatter workspace is regrown by the executor:
    // `symtn-operations` `a_prepared_structure_regrows_a_dropped_workspace`.)
    assert_eq!(
        again_cost, OUTPUT_ONLY,
        "the coefficients are not uploaded again: first {first_cost:?}, again {again_cost:?}"
    );
    assert_eq!(bits(&first), reference);
    assert_eq!(bits(&again), reference);
}

/// A stack whose contraction buffers do not fit the store limit: every call
/// allocates them and releases them at its end, the uploaded coefficients
/// stay, and the members do not change.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_stack_over_the_store_limit_sheds_its_buffers_and_stays_correct() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let cuda = &mut engine();
    // Both operands and the output are transformed.
    let case = crate::contract_cases::u1_reordered::<f64>(host);
    let mut stack = |tensor| {
        StackedTensorMap::pack(&[tensor; 5])
            .unwrap()
            .place(cuda)
            .unwrap()
    };
    let (lhs, rhs) = (stack(&case.lhs), stack(&case.rhs));
    let run = |cuda: &mut CudaEngine| uploads(|| lhs.contract(cuda, &rhs, case.spec()).unwrap());
    let payload = |stack: &StackedTensorMap<_, f64, Device>| -> Vec<Vec<u64>> {
        let host = &mut CpuEngine::serial();
        let stack = stack.place(host).unwrap();
        (0..5)
            .map(|i| {
                let member = stack.member(host, i).unwrap();
                let data = member.dense_data().unwrap();
                data.iter().map(|x| x.to_bits()).collect()
            })
            .collect()
    };
    let reference = payload(&run(cuda).0);
    assert_eq!(run(cuda).1, OUTPUT_ONLY, "everything fits");
    report(cuda, "warm");

    // One byte below what the device slots need next to every other entry.
    let (cache, scratch) = (slot(cuda, CACHE_SLOT), slot(cuda, SCRATCH_SLOT));
    let limit = store_bytes(cuda) - slot(cuda, HOST_SLOT).1 - 1;
    symtn::scratch::trim(cuda);
    set_byte_limit(cuda, limit);
    run(cuda);
    let costs = [(); 2].map(|()| {
        let (output, cost) = run(cuda);
        report(cuda, "over the limit");
        assert_eq!(payload(&output), reference);
        assert_eq!(slot(cuda, CACHE_SLOT), cache, "the coefficients stay");
        assert!(slot(cuda, SCRATCH_SLOT).1 < scratch.1, "the buffers go");
        assert!(store_bytes(cuda) <= limit);
        cost
    });
    assert_eq!(costs[0], costs[1], "every call costs the same");
    let [h2d_calls, h2d_bytes, allocs] = costs[0];
    assert_eq!((h2d_calls, h2d_bytes), (0, 0));
    assert!(allocs > OUTPUT_ONLY[2], "the buffers are allocated again");
}

/// A CUDA engine's byte limit does not follow its need: a value above it is
/// dropped, and the limit stays.
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_store_limit_never_raised() {
    let cuda = &mut engine();
    let store = cuda.take_extension_caches();
    let limits = store.limits();
    cuda.restore_extension_caches(store);
    let above = |_: &u8| 65 << 20;
    symtn_dense::engine_slot::checkin(cuda, 0u8, above, above, |_, _| {});
    assert_eq!(symtn_dense::engine_slot::checkout::<u8>(cuda), None);
    let store = cuda.take_extension_caches();
    assert_eq!(store.limits(), limits);
    cuda.restore_extension_caches(store);
}

/// `trim` releases everything; the next call is cold and its result is
/// unchanged.
#[test]
#[ignore = "requires a real CUDA device"]
fn trim_makes_the_next_call_cold() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let cuda = &mut engine();
    let source = su2_tensor(host, 0.0).place(cuda).unwrap();
    let warm = permute(cuda, &source);
    assert!(symtn::scratch::engine_stats(cuda).retained_bytes > 0);

    symtn::scratch::trim(cuda);
    assert_eq!(symtn::scratch::engine_stats(cuda).retained_bytes, 0);
    let (cold, cold_cost) = uploads(|| permute(cuda, &source));
    assert!(
        cold_cost[1] > 0,
        "the coefficient vector is uploaded again: {cold_cost:?}"
    );
    assert_eq!(bits(&cold), bits(&warm));
}

/// State is per engine: warming one engine leaves another on the same
/// device cold, and trimming one leaves the other warm.
#[test]
#[ignore = "requires a real CUDA device"]
fn two_engines_on_one_device_keep_separate_state() {
    let _serial = crate::counting_alloc::serial();
    let host = &mut CpuEngine::serial();
    let tensor = su2_tensor(host, 0.0);
    let (a, b) = (&mut engine(), &mut engine());
    let (source_a, source_b) = (tensor.place(a).unwrap(), tensor.place(b).unwrap());

    let reference = permute(a, &source_a);
    // The upload of B's source kept only B's empty slots, no device state.
    let (on_b, b_cost) = uploads(|| permute(b, &source_b));
    assert!(b_cost[1] > 0, "B starts cold: {b_cost:?}");
    assert!(symtn::scratch::engine_stats(b).retained_bytes > 0);

    symtn::scratch::trim(b);
    assert_eq!(symtn::scratch::engine_stats(b).retained_bytes, 0);
    assert!(
        symtn::scratch::engine_stats(a).retained_bytes > 0,
        "trimming B keeps A"
    );
    let (on_a, a_cost) = uploads(|| permute(a, &source_a));
    assert_eq!(a_cost, OUTPUT_ONLY, "A stays warm");
    assert_eq!(bits(&on_a), bits(&reference));
    assert_eq!(bits(&on_b), bits(&reference));
}
