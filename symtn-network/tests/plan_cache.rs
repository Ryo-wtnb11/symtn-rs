use crate::errors::Rejection as _;
use std::sync::{Arc, Barrier};
use symtn::{ContractSpec, Engine};

use symtn::sector::{charge, U1FusionRule};
use symtn::{GradedSpace, TensorMap};
use symtn_network::{plan_cache, PlanCacheConfig, ReplanPolicy, WorkspaceStats};

use crate::network_support;
use network_support::{net, op};

use crate::counting_alloc;
use crate::numerics;

fn space(provider: Arc<U1FusionRule>, dim: usize) -> GradedSpace<U1FusionRule> {
    GradedSpace::new(provider, [(charge(0), dim)]).unwrap()
}

fn pair(
    engine: &mut dyn Engine,
    space: &GradedSpace<U1FusionRule>,
    seed: u64,
) -> (TensorMap<U1FusionRule, f64>, TensorMap<U1FusionRule, f64>) {
    (
        TensorMap::rand_with_seed(engine, [space], [space], seed).unwrap(),
        TensorMap::rand_with_seed(engine, [space], [space], seed + 1).unwrap(),
    )
}

#[test]
fn typed_static_cache_preserves_hit_clear_and_workspace_stats() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let provider = Arc::new(U1FusionRule);
    let space = space(provider, 3);
    let (a, b) = pair(engine, &space, 10);

    let first = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    let cold = plan_cache::stats();
    assert_eq!((cold.misses, cold.hits, cold.entries), (1, 0, 1));
    assert_eq!(cold.topology_materializations, 1);
    let cold = plan_cache::workspace_stats(engine);
    assert_eq!(cold.workspaces_created, 1);
    assert_eq!(cold.idle_workspaces, 1);
    assert!(cold.retained_workspace_bytes > 0);

    let second = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    let warm = plan_cache::stats();
    assert_eq!(first.dense_data().unwrap(), second.dense_data().unwrap());
    assert_eq!((warm.misses, warm.hits, warm.entries), (1, 1, 1));
    assert_eq!(warm.topology_materializations, 1);
    let warm_workspaces = plan_cache::workspace_stats(engine);
    assert_eq!(warm_workspaces.workspace_reuses, 1);

    // The plans and their counters are the process's; the idle workspace is
    // the engine's, released by the engine's own reset.
    plan_cache::clear();
    assert_eq!(plan_cache::stats(), Default::default());
    assert_eq!(plan_cache::workspace_stats(engine), warm_workspaces);
    symtn::scratch::trim(engine);
    assert_eq!(
        plan_cache::workspace_stats(engine),
        WorkspaceStats::default()
    );
}

#[test]
fn parked_host_workspace_releases_provider_and_rebinds_exact_current_arc() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let first_provider = Arc::new(U1FusionRule);
    let first_weak = Arc::downgrade(&first_provider);
    let first_space = space(Arc::clone(&first_provider), 2);
    let (a, b) = pair(engine, &first_space, 20);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop((a, b, first_space, first_provider));
    assert!(first_weak.upgrade().is_none());

    let current_provider = Arc::new(U1FusionRule);
    let current_space = space(Arc::clone(&current_provider), 2);
    let (c, d) = pair(engine, &current_space, 30);
    let output = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&c, &d])
        .unwrap();
    assert!(std::ptr::eq(output.rule(), current_provider.as_ref()));
    assert_eq!(plan_cache::workspace_stats(engine).workspace_reuses, 1);
}

#[test]
fn dimension_drift_replans_into_the_same_cache_entry() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    plan_cache::configure(PlanCacheConfig {
        replan: ReplanPolicy::DriftFactor(1.5),
        ..Default::default()
    });
    let provider = Arc::new(U1FusionRule);
    let small = space(Arc::clone(&provider), 2);
    let large = space(provider, 5);
    let (a, b) = pair(engine, &small, 40);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    let (c, d) = pair(engine, &large, 50);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&c, &d])
            .unwrap(),
    );
    let stats = plan_cache::stats();
    assert_eq!((stats.misses, stats.replans, stats.entries), (1, 1, 1));
}

#[test]
fn disabled_cache_keeps_entries_and_counters_empty() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    plan_cache::configure(PlanCacheConfig {
        enabled: false,
        ..Default::default()
    });
    let space = space(Arc::new(U1FusionRule), 2);
    let (a, b) = pair(engine, &space, 60);
    let first = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    let second = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    assert_eq!(first.dense_data().unwrap(), second.dense_data().unwrap());
    assert_eq!(plan_cache::stats(), Default::default());
    assert_eq!(
        plan_cache::workspace_stats(engine),
        WorkspaceStats::default()
    );
}

#[test]
fn lru_hit_touches_entry_before_capacity_eviction() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    plan_cache::configure(PlanCacheConfig {
        capacity: 2,
        ..Default::default()
    });
    let space = space(Arc::new(U1FusionRule), 2);
    let (a, b) = pair(engine, &space, 70);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["k"], &["i"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop(
        net(&[op(&["j"], &["k"]), op(&["i"], &["j"])], &["k"], &["i"])
            .contract(engine, &[&b, &a])
            .unwrap(),
    );
    let before = plan_cache::stats();
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    assert_eq!(plan_cache::stats().hits, before.hits + 1);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["k"], &["i"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    let after = plan_cache::stats();
    assert_eq!(after.misses, before.misses + 1);
    assert_eq!(after.entries, 2);
}

#[test]
fn clear_drops_persisted_orders_and_turns_persistence_off() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    assert_eq!(plan_cache::load(""), 0);
    let first_space = space(Arc::new(U1FusionRule), 2);
    let (a, b) = pair(engine, &first_space, 82);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    let saved = plan_cache::save();

    assert_eq!(plan_cache::load(&saved), 1);
    assert_eq!(plan_cache::stats().persisted_orders, 1);
    plan_cache::clear();
    assert_eq!(plan_cache::stats(), Default::default());

    // The miss searches afresh: nothing is replayed, and with persistence off
    // the fresh order is not recorded either.
    let space = space(Arc::new(U1FusionRule), 2);
    let (c, d) = pair(engine, &space, 84);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&c, &d])
            .unwrap(),
    );
    let stats = plan_cache::stats();
    assert_eq!((stats.misses, stats.persisted_orders), (1, 0));
    assert!(!plan_cache::save().contains("TOPO "));
}

#[test]
fn persisted_orders_are_bounded_by_the_plan_cache_capacity() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    plan_cache::configure(PlanCacheConfig {
        capacity: 2,
        ..Default::default()
    });
    assert_eq!(plan_cache::load(""), 0);
    let space = space(Arc::new(U1FusionRule), 2);
    let (a, b) = pair(engine, &space, 86);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["k"], &["i"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i", "k"], &[])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    assert_eq!(plan_cache::stats().persisted_orders, 2);
    let saved = plan_cache::save();
    assert_eq!(saved.matches("TOPO ").count(), 2);

    // A loaded file larger than the bound keeps only the bound.
    plan_cache::configure(PlanCacheConfig {
        capacity: 1,
        ..Default::default()
    });
    assert_eq!(plan_cache::load(&saved), 2);
    assert_eq!(plan_cache::stats().persisted_orders, 1);
}

/// Threads on their own engines share one plan; each engine keeps its own
/// workspace.
#[test]
fn concurrent_cached_calls_share_one_plan_and_keep_one_workspace_per_engine() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let space = space(Arc::new(U1FusionRule), 8);
    let (a, b) = pair(engine, &space, 90);
    let expected = a
        .contract(engine, &b, ContractSpec::new(&[1], &[0], &[0], &[1]))
        .unwrap();
    let barrier = Arc::new(Barrier::new(8));
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            let barrier = Arc::clone(&barrier);
            let a = &a;
            let b = &b;
            handles.push(scope.spawn(move || {
                let engine = &mut symtn::CpuEngine::serial();
                barrier.wait();
                let out = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
                    .contract(engine, &[a, b])
                    .unwrap();
                let workspaces = plan_cache::workspace_stats(engine);
                assert_eq!(
                    (workspaces.workspaces_created, workspaces.idle_workspaces),
                    (1, 1)
                );
                out
            }));
        }
        // The cached plan may group the length-8 contraction differently from the
        // direct call, so each thread is compared to it under the tolerance
        // rule.
        for handle in handles {
            numerics::assert_slices_close(
                "cached vs direct contract",
                handle.join().unwrap().dense_data().unwrap(),
                expected.dense_data().unwrap(),
                8,
            );
        }
    });
    let stats = plan_cache::stats();
    assert_eq!((stats.entries, stats.misses, stats.hits), (1, 1, 7));
}

/// Two engines reach one plan (one miss, then a hit) but never one
/// workspace: each builds its own, and a later call reuses only its own.
#[test]
fn two_engines_share_one_plan_but_not_workspaces() {
    let _cache = crate::plan_cache_serial();
    let first = &mut symtn::CpuEngine::serial();
    let second = &mut symtn::CpuEngine::serial();
    let space = space(Arc::new(U1FusionRule), 3);
    let (a, b) = pair(first, &space, 95);
    let network = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"]);
    let on_first = network.contract(first, &[&a, &b]).unwrap();
    let on_second = network.contract(second, &[&a, &b]).unwrap();
    assert_eq!(
        on_first.dense_data().unwrap(),
        on_second.dense_data().unwrap()
    );
    let stats = plan_cache::stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (1, 1, 1));
    for engine in [&mut *first, &mut *second] {
        let workspaces = plan_cache::workspace_stats(engine);
        assert_eq!(
            (workspaces.workspaces_created, workspaces.workspace_reuses),
            (1, 0)
        );
    }

    drop(network.contract(first, &[&a, &b]).unwrap());
    assert_eq!(plan_cache::workspace_stats(first).workspace_reuses, 1);
    assert_eq!(plan_cache::workspace_stats(second).workspace_reuses, 0);
}

/// Dropping an engine frees the step results its idle workspace keeps. The
/// control engine runs the same calls with the cache disabled, so it keeps the
/// same eager scratch and no workspace; what dropping the warm engine frees
/// beyond the control is at least the kept intermediate's payload.
#[test]
fn dropping_an_engine_releases_its_idle_workspaces() {
    let _cache = crate::plan_cache_serial();
    const DIM: usize = 16;
    let space = space(Arc::new(U1FusionRule), DIM);
    let network = net(
        &[op(&["i"], &["j"]), op(&["j"], &["k"]), op(&["k"], &["l"])],
        &["i"],
        &["l"],
    );
    let operands = {
        let engine = &mut symtn::CpuEngine::serial();
        let (a, b) = pair(engine, &space, 160);
        let (c, _) = pair(engine, &space, 162);
        [a, b, c]
    };
    let refs: Vec<_> = operands.iter().collect();
    let warm_engine = |enabled: bool| {
        plan_cache::configure(PlanCacheConfig {
            enabled,
            ..Default::default()
        });
        let mut engine = symtn::CpuEngine::serial();
        for _ in 0..2 {
            drop(network.contract(&mut engine, &refs).unwrap());
        }
        engine
    };
    let mut kept = warm_engine(true);
    let mut control = warm_engine(false);
    assert!(plan_cache::workspace_stats(&mut kept).retained_workspace_bytes > 0);
    assert_eq!(
        plan_cache::workspace_stats(&mut control).retained_workspace_bytes,
        0
    );

    let ((), kept_drop) = counting_alloc::measure(|| drop(kept));
    let ((), control_drop) = counting_alloc::measure(|| drop(control));
    let payload = (DIM * DIM * std::mem::size_of::<f64>()) as u64;
    assert!(
        kept_drop.freed_bytes >= control_drop.freed_bytes + payload,
        "warm engine freed {} bytes, control {}",
        kept_drop.freed_bytes,
        control_drop.freed_bytes
    );
}

/// A contracted-leg mismatch is a metadata rejection, decided before the
/// plan lookup, so it leases (and quarantines) no workspace and the
/// next valid call reuses the idle one. Quarantine of a lease whose execution
/// fails is the lease-level `panic_quarantines_typed_workspace_lease` unit
/// test; after the preflight only a fault during execution can fail a call.
#[test]
fn a_metadata_rejection_leases_no_workspace_and_the_next_call_reuses_the_idle_one() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let local_space = space(Arc::new(U1FusionRule), 2);
    let other_space = space(Arc::new(U1FusionRule), 3);
    let (a, b) = pair(engine, &local_space, 100);
    let (_, foreign) = pair(engine, &other_space, 110);
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    let warm = (plan_cache::stats(), plan_cache::workspace_stats(engine));
    assert!(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &foreign])
            .is_invalid_argument("space mismatch for contracted label")
    );
    assert_eq!(
        (plan_cache::stats(), plan_cache::workspace_stats(engine)),
        warm
    );
    drop(
        net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
            .contract(engine, &[&a, &b])
            .unwrap(),
    );
    let stats = plan_cache::workspace_stats(engine);
    assert_eq!(stats.workspaces_created, 1);
    assert_eq!(stats.workspace_reuses, 1);
    assert_eq!(stats.idle_workspaces, 1);
}

/// `[i; l]` or `[l; i]` (as `output` says) of a three-tensor chain, so each
/// output is its own plan with one kept intermediate.
fn chain(output: [&str; 2]) -> symtn_network::Network {
    net(
        &[op(&["i"], &["j"]), op(&["j"], &["k"]), op(&["k"], &["l"])],
        &[output[0]],
        &[output[1]],
    )
}

/// The engine store's byte limit is what bounds the idle workspaces: under a
/// limit that holds the engine's scratch and one of two workspaces, the
/// second call's return sheds the least recently parked one, and the next
/// calls stay correct, warm for the kept plan and cold for the shed one.
#[test]
fn store_limit_sheds_least_recent_workspace() {
    use std::num::NonZeroUsize;
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheSelector};

    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let space = space(Arc::new(U1FusionRule), 64);
    let (a, b) = pair(engine, &space, 130);
    let (c, _) = pair(engine, &space, 132);
    let (first, second) = (chain(["i", "l"]), chain(["l", "i"]));

    let unbounded = &mut symtn::CpuEngine::serial();
    let expected = first.contract(unbounded, &[&a, &b, &c]).unwrap();
    let one = plan_cache::workspace_stats(unbounded).retained_workspace_bytes;
    drop(second.contract(unbounded, &[&a, &b, &c]).unwrap());
    assert_eq!(plan_cache::workspace_stats(unbounded).idle_workspaces, 2);
    let store = unbounded.take_extension_caches();
    let both = store.stats(ExtensionCacheSelector::All).retained_bytes;
    unbounded.restore_extension_caches(store);

    // Half a workspace short of both: far from either outcome's boundary.
    let limit = NonZeroUsize::new(both - one / 2).unwrap();
    let mut store = engine.take_extension_caches();
    store.set_limits(store.limits().with_max_retained_bytes(limit));
    engine.restore_extension_caches(store);
    drop(first.contract(engine, &[&a, &b, &c]).unwrap());
    drop(second.contract(engine, &[&a, &b, &c]).unwrap());
    let shed = plan_cache::workspace_stats(engine);
    assert_eq!(
        (shed.idle_workspaces, shed.workspace_byte_evictions),
        (1, 1)
    );

    drop(second.contract(engine, &[&a, &b, &c]).unwrap());
    assert_eq!(plan_cache::workspace_stats(engine).workspace_reuses, 1);
    let rebuilt = first.contract(engine, &[&a, &b, &c]).unwrap();
    assert_eq!(plan_cache::workspace_stats(engine).workspaces_created, 3);
    assert_eq!(
        rebuilt.dense_data().unwrap(),
        expected.dense_data().unwrap()
    );
}

/// The idle workspace of another network is not need: one above the default
/// limit is kept until a different network runs, and the automatic limit does
/// not rise to hold both.
#[test]
fn automatic_limit_not_raised_for_another_network() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let provider = Arc::new(U1FusionRule);
    let [two, eight, wide] = [2, 8, 3072].map(|dim| space(provider.clone(), dim));
    let mut operands = |[i, j, k, l]: [&GradedSpace<U1FusionRule>; 4]| {
        [(i, j), (j, k), (k, l)]
            .map(|(row, col)| TensorMap::<_, f64>::rand_with_seed(engine, [row], [col], 1).unwrap())
    };
    let small = operands([&two, &eight, &two, &eight]);
    let large = operands([&wide, &two, &wide, &two]);
    let (first, second) = (chain(["i", "l"]), chain(["l", "i"]));
    let mut run = |network: &symtn_network::Network, [a, b, c]: &[TensorMap<_, f64>; 3]| {
        drop(network.contract(engine, &[a, b, c]).unwrap());
        plan_cache::workspace_stats(engine)
    };
    // The small operands fix the order that contracts `a` and `b` first, whose
    // `wide` by `wide` result the large ones then keep.
    run(&first, &small);
    let kept = run(&first, &large);
    assert_eq!(kept.idle_workspaces, 1);
    assert!(kept.retained_workspace_bytes >= 3072 * 3072 * 8);

    let after = run(&second, &small);
    assert_eq!(
        (after.idle_workspaces, after.workspace_byte_evictions),
        (1, 1)
    );
}

/// `plan_cache::clear` reaches no engine, so the workspace of a dropped plan
/// goes when the engine next creates one.
#[test]
fn cold_create_drops_dead_plan_workspace() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let space = space(Arc::new(U1FusionRule), 4);
    let (a, b) = pair(engine, &space, 134);
    let (c, _) = pair(engine, &space, 136);
    let network = chain(["i", "l"]);
    drop(network.contract(engine, &[&a, &b, &c]).unwrap());
    let before = plan_cache::workspace_stats(engine);
    assert_eq!(before.idle_workspaces, 1);

    plan_cache::clear();
    drop(network.contract(engine, &[&a, &b, &c]).unwrap());
    let after = plan_cache::workspace_stats(engine);
    assert_eq!(after.workspaces_created, 2);
    assert_eq!(
        (after.idle_workspaces, after.retained_workspace_bytes),
        (1, before.retained_workspace_bytes)
    );
}

#[test]
fn a_smaller_capacity_bounds_each_engine_at_its_next_return() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    plan_cache::configure(PlanCacheConfig {
        capacity: 2,
        ..Default::default()
    });
    let space = space(Arc::new(U1FusionRule), 8);
    let (a, b) = pair(engine, &space, 140);
    let (c, _) = pair(engine, &space, 142);
    let call = |engine: &mut dyn Engine, output: [&str; 2]| {
        drop(chain(output).contract(engine, &[&a, &b, &c]).unwrap())
    };
    call(engine, ["i", "l"]);
    call(engine, ["l", "i"]);
    let initial = (plan_cache::stats(), plan_cache::workspace_stats(engine));
    assert_eq!((initial.0.entries, initial.1.idle_workspaces), (2, 2));

    plan_cache::configure(PlanCacheConfig {
        capacity: 1,
        ..Default::default()
    });
    assert_eq!(plan_cache::stats().entries, 1);
    assert_eq!(plan_cache::workspace_stats(engine), initial.1);
    // The resident plan's call returns under the new bound and evicts the
    // other plan's workspace, the least recently parked.
    call(engine, ["l", "i"]);
    let shrunk = plan_cache::workspace_stats(engine);
    assert_eq!(shrunk.idle_workspaces, 1);
    assert_eq!(shrunk.workspace_byte_evictions, 1);
    assert!(shrunk.retained_workspace_bytes < initial.1.retained_workspace_bytes);

    // Disabled, calls keep nothing and leave the engine as it was.
    plan_cache::configure(PlanCacheConfig {
        enabled: false,
        ..Default::default()
    });
    call(engine, ["l", "i"]);
    assert_eq!(plan_cache::stats().entries, 0);
    assert_eq!(plan_cache::workspace_stats(engine), shrunk);
}

/// `plan_cache::configure` is the only setter; a transition that
/// keeps the cache enabled and does not shrink it must keep every compiled
/// plan and idle workspace, so the next call is a hit, not a re-plan.
#[test]
fn enabled_reconfiguration_retains_plans_and_workspaces() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    let space = space(Arc::new(U1FusionRule), 3);
    let (a, b) = pair(engine, &space, 150);
    let cold = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    let before = plan_cache::stats();
    let before_workspaces = plan_cache::workspace_stats(engine);
    assert_eq!(
        (
            before.misses,
            before.entries,
            before_workspaces.idle_workspaces
        ),
        (1, 1, 1)
    );

    let grown = PlanCacheConfig {
        capacity: 2 * plan_cache::config().capacity,
        replan: ReplanPolicy::AlwaysReuse,
        ..Default::default()
    };
    plan_cache::configure(grown.clone());
    let config = plan_cache::config();
    assert_eq!(
        (config.capacity, config.replan),
        (grown.capacity, grown.replan)
    );
    assert_eq!(plan_cache::stats().entries, 1);
    assert_eq!(plan_cache::workspace_stats(engine), before_workspaces);

    let warm = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&a, &b])
        .unwrap();
    let after = plan_cache::stats();
    assert_eq!((after.misses, after.hits, after.replans), (1, 1, 0));
    assert_eq!(
        plan_cache::workspace_stats(engine).workspace_reuses,
        before_workspaces.workspace_reuses + 1
    );
    assert_eq!(cold.dense_data().unwrap(), warm.dense_data().unwrap());
}

#[test]
fn output_order_and_split_key_separate_cached_step_specs() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::CpuEngine::serial();
    // The last step writes the requested output orientation in its own
    // ContractSpec, so that spec is part of the cached plan. Networks that
    // differ only in output order or split must neither share an entry nor
    // replay each other's spec.
    let provider = Arc::new(U1FusionRule);
    let (p, q, c, r) = (
        space(Arc::clone(&provider), 2),
        space(Arc::clone(&provider), 3),
        space(Arc::clone(&provider), 4),
        space(Arc::clone(&provider), 5),
    );
    let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, [&p, &q], [&c], 71).unwrap();
    let b = TensorMap::rand_with_seed(engine, [&c], [&r], 72).unwrap();
    let chain = a
        .contract(engine, &b, ContractSpec::new(&[2], &[0], &[0, 1], &[2]))
        .unwrap();
    let run = |engine: &mut dyn Engine, which: usize| match which {
        0 => net(
            &[op(&["p", "q"], &["c"]), op(&["c"], &["r"])],
            &["p", "q"],
            &["r"],
        )
        .contract(engine, &[&a, &b])
        .unwrap(),
        1 => net(
            &[op(&["p", "q"], &["c"]), op(&["c"], &["r"])],
            &["p", "r"],
            &["q"],
        )
        .contract(engine, &[&a, &b])
        .unwrap(),
        _ => net(
            &[op(&["p", "q"], &["c"]), op(&["c"], &["r"])],
            &["q", "p"],
            &["r"],
        )
        .contract(engine, &[&a, &b])
        .unwrap(),
    };
    let expected = [
        chain.clone(),
        chain.permute(engine, &[0, 2], &[1]).unwrap(),
        chain.permute(engine, &[1, 0], &[2]).unwrap(),
    ];
    for round in 0..2 {
        for (which, expected) in expected.iter().enumerate() {
            let actual = run(engine, which);
            assert_eq!(actual.codomain(), expected.codomain(), "{round}/{which}");
            assert_eq!(actual.domain(), expected.domain(), "{round}/{which}");
            assert_eq!(
                actual.dense_data().unwrap(),
                expected.dense_data().unwrap(),
                "{round}/{which}"
            );
        }
    }
    let stats = plan_cache::stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (3, 3, 3));
}
