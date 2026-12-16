use super::Optimizer;
use super::{needs_replan, ReplanPolicy, WorkspaceBudget, WorkspacePools};
use crate::network::NetworkExecutionWorkspace;
use crate::su2::Su2Rule;
use crate::{Network, TemporaryLabel};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};
use symtn::sector::U1FusionRule;
use symtn::typed::Complex64;
use symtn::typed::{ContractSpec, GradedSpace, TensorMap};

/// Plan-cache state a metadata rejection must leave as it was: every
/// counter and workspace statistic, and the network aliases.
#[derive(Debug, PartialEq)]
struct CacheState {
    stats: super::PlanCacheStats,
    aliases: Option<usize>,
}

fn cache_state(runtime: &symtn::typed::Runtime) -> CacheState {
    CacheState {
        stats: super::plan_cache_stats(runtime),
        aliases: super::with_plan_cache(runtime, |_, slot| {
            super::existing_cache_mut(slot).map(|cache| {
                cache
                    .network_aliases
                    .iter()
                    .map(|(_, aliases)| aliases.len())
                    .sum::<usize>()
            })
        }),
    }
}

type Call<'a> = &'a dyn Fn(&mut dyn symtn::typed::Engine) -> Result<(), String>;

/// `reject` is rejected on the plan-cache miss, topology-hit and
/// alias-hit paths of the `Network::contract` call that `accept` publishes,
/// leaving [`CacheState`] and `extra` (device transfers) unchanged, with
/// one error on every path, which is returned.
fn assert_rejected_before_the_lookup<X: PartialEq + std::fmt::Debug>(
    engine: &mut dyn symtn::typed::Engine,
    runtime: &symtn::typed::Runtime,
    what: &str,
    accept: Call<'_>,
    reject: Call<'_>,
    extra: &dyn Fn() -> X,
) -> String {
    let clear_aliases = || {
        super::with_plan_cache(runtime, |_, slot| {
            super::existing_cache_mut(slot)
                .unwrap()
                .network_aliases
                .clear();
        })
    };
    let rejected = |engine: &mut dyn symtn::typed::Engine, path: &str| {
        let before = (cache_state(runtime), extra());
        let error = reject(engine).expect_err(what);
        assert_eq!((cache_state(runtime), extra()), before, "{what}: {path}");
        error
    };

    super::clear_plan_cache(runtime);
    let error = rejected(engine, "miss");
    assert_eq!(super::plan_cache_stats(runtime).entries, 0, "{what}");

    accept(engine).unwrap();
    clear_aliases();
    assert_eq!(cache_state(runtime).aliases, Some(0), "{what}: setup");
    assert_eq!(
        rejected(engine, "topology hit"),
        error,
        "{what}: topology hit"
    );
    // Non-vacuity: the same site accepted is a topology hit, which
    // installs the alias the next rejection meets.
    let hits = super::plan_cache_stats(runtime).hits;
    accept(engine).unwrap();
    assert_eq!(super::plan_cache_stats(runtime).hits, hits + 1, "{what}");
    assert_eq!(cache_state(runtime).aliases, Some(1), "{what}: alias");

    assert_eq!(rejected(engine, "alias hit"), error, "{what}: alias hit");
    let hits = super::plan_cache_stats(runtime).hits;
    accept(engine).unwrap();
    assert_eq!(super::plan_cache_stats(runtime).hits, hits + 1, "{what}");
    error
}

/// The two networks of the metadata-rejection tests: `[i; k] = a[i; j] * b[j; k]`, and
/// a contraction of two codomain legs, neither read as a dual,
/// `[i; k] = a[i, j;] * b[j, k;]`. Each is one topology for every
/// provider and storage, so a probe operand meets the plan a U(1) operand
/// of the same leg dimensions published.
fn pair<T>(engine: &mut dyn symtn::typed::Engine, a: &T, b: &T) -> Result<(), String>
where
    T: crate::NetworkOperand,
    T::Error: std::fmt::Display,
{
    Network::new(
        vec![vec!["i", "j"], vec!["j", "k"]],
        vec![false, false],
        vec![1, 1],
        vec!["i", "k"],
        Some(1),
    )
    .unwrap()
    .contract(engine, &[a, b])
    .map(drop)
    .map_err(|error| error.to_string())
}

fn codomain_pair<T>(engine: &mut dyn symtn::typed::Engine, a: &T, b: &T) -> Result<(), String>
where
    T: crate::NetworkOperand,
    T::Error: std::fmt::Display,
{
    Network::new(
        vec![vec!["i", "j"], vec!["j", "k"]],
        vec![false, false],
        vec![2, 2],
        vec!["i", "k"],
        Some(1),
    )
    .unwrap()
    .contract(engine, &[a, b])
    .map(drop)
    .map_err(|error| error.to_string())
}

/// The operands of the metadata-rejection tests, every leg of dimension 2: `v` has two
/// sectors, `w` one, and `v*` is `v`'s dual.
struct Rejections<T, P> {
    a: T,
    b: T,
    b_sector: T,
    b_dual: T,
    probe_a: P,
    probe_b: P,
    /// `[x, x;]`, `[x*, x;]` and its two impostors for a contraction of
    /// two undualised codomain legs, `x = {0: 1, 1: 2}`.
    cc_a: T,
    cc_b: T,
    cc_degeneracy: T,
    cc_flag: T,
}

type ProbeMap<const ANYONIC: bool> =
    TensorMap<crate::braiding_probe::RealBraidingProbe<ANYONIC>, f64>;

fn rejections(
    engine: &mut dyn symtn::typed::Engine,
    runtime: &symtn::typed::Runtime,
) -> Rejections<TensorMap<U1FusionRule, f64>, ProbeMap<true>> {
    use crate::braiding_probe::{ProbeSector, RealBraidingProbe};
    use symtn::sector::U1Irrep;
    let provider = Arc::new(U1FusionRule);
    let v = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let w = GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let v_dual = v.dual().unwrap();
    let x = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 2)],
    )
    .unwrap();
    // The sectors of `x*` with the degeneracies swapped, and the sectors
    // and degeneracies of `x*` on a leg that is not dual.
    let x_degeneracy = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap()
    .dual()
    .unwrap();
    let x_flag = GradedSpace::try_new(
        Arc::clone(&provider),
        [
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(-1).unwrap(), 2),
        ],
    )
    .unwrap();
    let x_dual = x.dual().unwrap();
    // Oracle: the dualise-and-compare the preflight replaced.
    assert!(x_degeneracy != x_dual && x_flag != x_dual);
    assert_eq!(x_degeneracy.dim().unwrap(), x_dual.dim().unwrap());
    assert_eq!(x_flag.dim().unwrap(), x_dual.dim().unwrap());
    let p = GradedSpace::try_new(Arc::new(RealBraidingProbe::<true>), [(ProbeSector, 2)]).unwrap();
    let u1 = |engine: &mut dyn symtn::typed::Engine,
              codomain: &[&GradedSpace<U1FusionRule>],
              domain: &[&GradedSpace<U1FusionRule>],
              seed| {
        TensorMap::<U1FusionRule, f64>::rand_with_seed(
            engine,
            runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            seed,
        )
        .unwrap()
    };
    let probe = |engine: &mut dyn symtn::typed::Engine, rank: usize, seed| {
        TensorMap::rand_with_seed(engine, runtime, vec![&p; rank], vec![&p; rank], seed).unwrap()
    };
    Rejections {
        a: u1(engine, &[&v], &[&v], 1_371_000),
        b: u1(engine, &[&v], &[&v], 1_371_001),
        b_sector: u1(engine, &[&w], &[&v], 1_371_002),
        b_dual: u1(engine, &[&v_dual], &[&v], 1_371_003),
        probe_a: probe(engine, 1, 1_371_007),
        probe_b: probe(engine, 1, 1_371_008),
        cc_a: u1(engine, &[&x, &x], &[], 1_371_010),
        cc_b: u1(engine, &[&x_dual, &x], &[], 1_371_011),
        cc_degeneracy: u1(engine, &[&x_degeneracy, &x], &[], 1_371_012),
        cc_flag: u1(engine, &[&x_flag, &x], &[], 1_371_013),
    }
}

/// An execution that fails after the lease quarantines the
/// leased workspace instead of recycling buffers the failure may have
/// disturbed, and the next call builds a fresh one. After the metadata
/// preflight only a runtime fault fails an execution, so the fault is
/// injected through the executor `execute_leased` already takes.
#[test]
fn a_failed_execution_quarantines_its_lease() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = symtn::typed::Runtime::new();
    let o = rejections(engine, &runtime);
    let tensors = [&o.a, &o.b];
    let network = Network::new(
        vec![vec!["i", "j"], vec!["j", "k"]],
        vec![false, false],
        vec![1, 1],
        vec!["i", "k"],
        Some(1),
    )
    .unwrap();
    let cached = super::get_or_plan_network(&network, &tensors, &Default::default()).unwrap();
    cached
        .execute(&mut symtn::typed::ExecContext::engines(engine), &tensors)
        .unwrap();
    let warm = super::plan_cache_stats(&runtime);
    assert_eq!(warm.idle_workspaces, 1, "a success recycles its lease");

    let failed = cached.execute_leased(&tensors, |_, _, _| {
        Err(symtn::typed::Error::InvalidArgument(
            "injected fault".to_string(),
        ))
    });
    assert!(failed.is_err());
    let after = super::plan_cache_stats(&runtime);
    assert_eq!(after.idle_workspaces, 0, "the failed lease is quarantined");

    cached
        .execute(&mut symtn::typed::ExecContext::engines(engine), &tensors)
        .unwrap();
    let rebuilt = super::plan_cache_stats(&runtime);
    assert_eq!(
        rebuilt.workspaces_created,
        after.workspaces_created + 1,
        "the quarantined workspace is replaced, not resurrected"
    );
}

/// A written `;` split that is not the tensor's codomain rank is
/// rejected before the plan-cache lookup on the miss, topology-hit and
/// alias-hit paths of the same `Network`, so the alias the accepted call
/// installed (keyed by the network, not the tensors) is never reached.
#[test]
fn a_mismatched_written_split_leaves_the_plan_cache_untouched_on_every_path() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = symtn::typed::Runtime::new();
    let o = rejections(engine, &runtime);
    let none = || ();
    for (what, accept, reject, split, rank) in [
        (
            "split 1 on codomain rank 2",
            &(|engine: &mut dyn symtn::typed::Engine| pair(engine, &o.a, &o.b)) as Call<'_>,
            &(|engine: &mut dyn symtn::typed::Engine| pair(engine, &o.cc_a, &o.cc_b)) as Call<'_>,
            1,
            2,
        ),
        (
            "split 2 on codomain rank 1",
            &|engine: &mut dyn symtn::typed::Engine| codomain_pair(engine, &o.cc_a, &o.cc_b),
            &|engine: &mut dyn symtn::typed::Engine| codomain_pair(engine, &o.a, &o.b),
            2,
            1,
        ),
    ] {
        let error =
            assert_rejected_before_the_lookup(engine, &runtime, what, accept, reject, &none);
        assert_eq!(
            error,
            format!(
                "invalid argument: operand 0 puts {split} label(s) before `;` but the tensor's codomain rank is {rank}"
            ),
            "{what}"
        );
    }
}

/// A Host `Network::contract` whose operands are
/// inadmissible from metadata alone — a contracted leg of another sector
/// structure or of the wrong duality, or a non-symmetric braiding that
/// contracts — is rejected before the plan-cache lookup on the miss,
/// topology-hit and alias-hit paths: counters, workspaces and network
/// aliases stay as they were, and the error is one text on every path,
/// the typed `contract`'s for braiding.
#[test]
fn host_metadata_rejections_leave_the_plan_cache_untouched_on_every_path() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = symtn::typed::Runtime::new();
    let o = rejections(engine, &runtime);
    let none = || ();
    let accept_pair = |engine: &mut dyn symtn::typed::Engine| pair(engine, &o.a, &o.b);
    let accept_codomain =
        |engine: &mut dyn symtn::typed::Engine| codomain_pair(engine, &o.cc_a, &o.cc_b);
    for (what, accept, reject, label) in [
        (
            "degeneracy",
            &accept_codomain as Call<'_>,
            &(|engine: &mut dyn symtn::typed::Engine| {
                codomain_pair(engine, &o.cc_a, &o.cc_degeneracy)
            }) as Call<'_>,
            "j",
        ),
        (
            "undualised flag",
            &accept_codomain,
            &|engine: &mut dyn symtn::typed::Engine| codomain_pair(engine, &o.cc_a, &o.cc_flag),
            "j",
        ),
        (
            "sector",
            &accept_pair as Call<'_>,
            &(|engine: &mut dyn symtn::typed::Engine| pair(engine, &o.a, &o.b_sector)) as Call<'_>,
            "j",
        ),
        (
            "duality",
            &accept_pair,
            &|engine: &mut dyn symtn::typed::Engine| pair(engine, &o.a, &o.b_dual),
            "j",
        ),
    ] {
        let error =
            assert_rejected_before_the_lookup(engine, &runtime, what, accept, reject, &none);
        assert!(
            error.starts_with(&format!(
                "invalid argument: space mismatch for contracted label `{label}` between operand 0 leg 1 and operand 1 leg 0"
            )),
            "{what}: {error}"
        );
    }

    let contract_error = o
        .probe_a
        .contract(
            engine,
            &o.probe_b,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap_err()
        .to_string();
    let error = assert_rejected_before_the_lookup(
        engine,
        &runtime,
        "non-symmetric",
        &accept_pair,
        &|engine: &mut dyn symtn::typed::Engine| pair(engine, &o.probe_a, &o.probe_b),
        &none,
    );
    assert_eq!(error, contract_error, "non-symmetric");
}

/// The metadata rejections on the device: the same rejections, before any lease or plan
/// lookup, with the Host's error; the plan cache and the device stay untouched on
/// every path.
///
/// The transfer counters are process-wide: run with `--test-threads=1`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn device_metadata_rejections_leave_state_untouched() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda =
        &mut symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let runtime = symtn::typed::Runtime::new();
    let h = rejections(engine, &runtime);
    let (probe_a, probe_b) = (
        h.probe_a.place(&mut *cuda).unwrap(),
        h.probe_b.place(&mut *cuda).unwrap(),
    );
    let mut lift = |tensor: &TensorMap<U1FusionRule, f64>| tensor.place(&mut *cuda).unwrap();
    let (a, b, b_sector, b_dual) = (lift(&h.a), lift(&h.b), lift(&h.b_sector), lift(&h.b_dual));
    let (cc_a, cc_b, cc_degeneracy, cc_flag) = (
        lift(&h.cc_a),
        lift(&h.cc_b),
        lift(&h.cc_degeneracy),
        lift(&h.cc_flag),
    );
    let transfers = symtn::expert::cuda_transfer_stats;
    let accept_pair = |e: &mut dyn symtn::typed::Engine| pair(e, &a, &b);
    let accept_codomain = |e: &mut dyn symtn::typed::Engine| codomain_pair(e, &cc_a, &cc_b);
    // Warm the engine so lazily created state is not attributed to the
    // rejected calls.
    accept_pair(cuda).unwrap();
    for (what, accept, reject, host) in [
        (
            "degeneracy",
            &accept_codomain as Call<'_>,
            &(|e: &mut dyn symtn::typed::Engine| codomain_pair(e, &cc_a, &cc_degeneracy))
                as Call<'_>,
            codomain_pair(engine, &h.cc_a, &h.cc_degeneracy),
        ),
        (
            "undualised flag",
            &accept_codomain,
            &|e: &mut dyn symtn::typed::Engine| codomain_pair(e, &cc_a, &cc_flag),
            codomain_pair(engine, &h.cc_a, &h.cc_flag),
        ),
        (
            "sector",
            &accept_pair,
            &(|e: &mut dyn symtn::typed::Engine| pair(e, &a, &b_sector)) as Call<'_>,
            pair(engine, &h.a, &h.b_sector),
        ),
        (
            "duality",
            &accept_pair,
            &|e: &mut dyn symtn::typed::Engine| pair(e, &a, &b_dual),
            pair(engine, &h.a, &h.b_dual),
        ),
        (
            "non-symmetric",
            &accept_pair,
            &|e: &mut dyn symtn::typed::Engine| pair(e, &probe_a, &probe_b),
            pair(engine, &h.probe_a, &h.probe_b),
        ),
    ] {
        let error =
            assert_rejected_before_the_lookup(cuda, &runtime, what, accept, reject, &transfers);
        assert_eq!(Err(error), host, "{what}");
    }
}

/// `Network` labels are arbitrary strings, so a label holding the
/// key's separators must not make two topologies share a persisted key.
/// Unescaped, both of these would be `0:1:1:a,b`.
#[test]
fn topology_text_keeps_separator_labels_distinct() {
    let topology = |labels: &[&str]| super::NetworkTopology {
        operands: vec![super::OperandTopology {
            labels: labels.iter().copied().map(TemporaryLabel::from).collect(),
            conj: false,
            codomain_rank: 1,
            written_split: 1,
        }],
        output: Vec::new(),
        output_codomain_rank: Some(0),
        optimizer: Optimizer::default(),
    };
    let joined = super::topology_text(&topology(&["a,b"]));
    let split = super::topology_text(&topology(&["a", "b"]));
    assert_ne!(joined, split);
    let line_break = super::topology_text(&topology(&["a\nTOPO x"]));
    assert!(!line_break.contains('\n'), "{line_break}");
}

#[test]
fn replan_policy_matches_dimension_drift_semantics() {
    let snapshot = vec![vec![2, 3]];
    assert!(!needs_replan(
        ReplanPolicy::AlwaysReuse,
        &snapshot,
        &[vec![2]],
    ));
    assert!(!needs_replan(
        ReplanPolicy::AlwaysReuse,
        &snapshot,
        &[vec![9, 11]],
    ));
    assert!(needs_replan(
        ReplanPolicy::DriftFactor(2.0),
        &snapshot,
        &[vec![5, 3]],
    ));
}

#[test]
fn panic_quarantines_typed_workspace_lease() {
    let pools = WorkspacePools::default();
    let pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe({
        let pool = pool.clone();
        move || {
            let _lease = pool.lease();
            panic!("injected workspace panic");
        }
    }));
    assert!(result.is_err());
    assert!(pool.available.lock().unwrap().is_empty());
    let mut lease = pool.lease();
    lease.commit_recycling();
    drop(lease);
    assert_eq!(
        pools
            .counters
            .created
            .load(std::sync::atomic::Ordering::Relaxed),
        2
    );
}

#[test]
fn active_lease_return_after_typed_pool_eviction_is_not_retained() {
    let pools = WorkspacePools::default();
    let first = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let mut lease = first.lease();
    lease.commit_recycling();
    drop(pools.pool::<U1FusionRule, Complex64, Vec<Complex64>>());
    drop(pools.pool::<Su2Rule, f64, Vec<f64>>());
    assert!(!first.registered.load(Ordering::SeqCst));
    drop(lease);
    assert!(first.available.lock().unwrap().is_empty());
    assert_eq!(pools.counters.idle.load(Ordering::SeqCst), 0);
}

#[test]
fn active_lease_return_after_plan_clear_is_not_retained() {
    let pools = WorkspacePools::default();
    let pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let mut lease = pool.lease();
    lease.commit_recycling();
    pools.deactivate_all();
    drop(lease);
    assert!(pool.available.lock().unwrap().is_empty());
    assert_eq!(pools.counters.idle.load(Ordering::SeqCst), 0);
}

#[test]
fn deactivated_registry_rejects_late_typed_pool_creation() {
    let pools = WorkspacePools::default();
    pools.deactivate_all();
    let pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    assert!(!pool.registered.load(Ordering::SeqCst));
    let mut lease = pool.lease();
    lease.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(16));
    lease.commit_recycling();
    drop(lease);
    assert!(pool.available.lock().unwrap().is_empty());
    assert_eq!(pools.budget.snapshot(), (0, 0, 0, 0, 0));
}

#[test]
fn budget_rotation_rejects_old_return_and_accepts_new_pool() {
    let budget = Arc::new(WorkspaceBudget::new(usize::MAX));
    let pools = WorkspacePools::new(Arc::clone(&budget));
    let old = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let mut stale = old.lease();
    stale.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(16));
    stale.commit_recycling();
    pools.rotate_all();
    drop(stale);
    assert!(old.available.lock().unwrap().is_empty());

    let current = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    assert!(current.registered.load(Ordering::SeqCst));
    let mut lease = current.lease();
    lease.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(16));
    lease.commit_recycling();
    drop(lease);
    assert_eq!(current.available.lock().unwrap().len(), 1);
    let (retained, _, admissions, rejections, _) = budget.snapshot();
    assert!(retained > 0);
    assert_eq!((admissions, rejections), (1, 0));
}

#[test]
fn concurrent_whole_returns_keep_one_workspace_within_the_budget() {
    let probe = NetworkExecutionWorkspace::<U1FusionRule, f64>::with_test_slot_capacity(32);
    let charge = probe.retained_idle_bytes();
    assert!(charge > 0);
    let budget = Arc::new(WorkspaceBudget::new(charge));
    let pools = WorkspacePools::new(Arc::clone(&budget));
    let pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let mut first = pool.lease();
    let mut second = pool.lease();
    first.workspace = Some(probe);
    second.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(32));
    first.commit_recycling();
    second.commit_recycling();
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let first_barrier = Arc::clone(&barrier);
        let second_barrier = Arc::clone(&barrier);
        scope.spawn(move || {
            first_barrier.wait();
            drop(first);
        });
        scope.spawn(move || {
            second_barrier.wait();
            drop(second);
        });
    });
    // Whichever returns second evicts the first: never both, never none.
    assert_eq!(pool.available.lock().unwrap().len(), 1);
    assert_eq!(pools.counters.idle.load(Ordering::SeqCst), 1);
    assert_eq!(budget.snapshot(), (charge, charge, 2, 0, 1));
}

#[test]
fn typed_pools_share_one_plan_wide_byte_owner() {
    let f64_probe = NetworkExecutionWorkspace::<U1FusionRule, f64>::with_test_slot_capacity(8);
    let complex_probe =
        NetworkExecutionWorkspace::<U1FusionRule, Complex64>::with_test_slot_capacity(8);
    let f64_charge = f64_probe.retained_idle_bytes();
    let complex_charge = complex_probe.retained_idle_bytes();
    let budget = Arc::new(WorkspaceBudget::new(f64_charge + complex_charge - 1));
    let pools = WorkspacePools::new(Arc::clone(&budget));

    let f64_pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let complex_pool = pools.pool::<U1FusionRule, Complex64, Vec<Complex64>>();
    let mut f64_lease = f64_pool.lease();
    let mut complex_lease = complex_pool.lease();
    f64_lease.workspace = Some(f64_probe);
    complex_lease.workspace = Some(complex_probe);
    f64_lease.commit_recycling();
    complex_lease.commit_recycling();
    drop(f64_lease);
    drop(complex_lease);

    // One budget across both typed pools: the later return evicts the
    // earlier one instead of being rejected.
    assert!(f64_pool.available.lock().unwrap().is_empty());
    assert_eq!(complex_pool.available.lock().unwrap().len(), 1);
    let (retained, _, admissions, rejections, evictions) = budget.snapshot();
    assert_eq!(retained, complex_charge);
    assert_eq!((admissions, rejections, evictions), (2, 0, 1));
}

/// One call of a pool whose execution needs `slots` slots: a reused
/// workspace already has them, a fresh one grows to them.
fn run_call<D>(pool: &Arc<super::WorkspacePool<U1FusionRule, D, Vec<D>>>, slots: usize)
where
    D: symtn::typed::TensorScalar,
{
    let mut lease = pool.lease();
    if lease.workspace().slot_capacity() < slots {
        lease.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(slots));
    }
    lease.commit_recycling();
}

#[test]
fn an_idle_workspace_admission_does_not_depend_on_which_pool_parked_first() {
    const SLOTS: usize = 32;
    const CALLS: u64 = 3;
    let f64_charge = NetworkExecutionWorkspace::<U1FusionRule, f64>::with_test_slot_capacity(SLOTS)
        .retained_idle_bytes();
    let complex_charge =
        NetworkExecutionWorkspace::<U1FusionRule, Complex64>::with_test_slot_capacity(SLOTS)
            .retained_idle_bytes();
    // Each fits alone, both never.
    let budget = Arc::new(WorkspaceBudget::new(f64_charge + complex_charge - 1));
    let pools = WorkspacePools::new(Arc::clone(&budget));
    let f64_pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let complex_pool = pools.pool::<U1FusionRule, Complex64, Vec<Complex64>>();
    let created = || pools.counters.created.load(Ordering::Relaxed);

    // Windows of calls alternate between the pools; first come, first kept
    // would reject every complex return behind the parked f64 workspace.
    for window in 0..4u64 {
        let before = created();
        for _ in 0..CALLS {
            if window % 2 == 0 {
                run_call(&f64_pool, SLOTS);
            } else {
                run_call(&complex_pool, SLOTS);
            }
        }
        // Only the window's first call allocates: the other pool's earlier
        // workspace was evicted for it (from the second window on).
        assert_eq!(created() - before, 1, "window {window}");
        let (f64_idle, complex_idle, retained) = if window % 2 == 0 {
            (1, 0, f64_charge)
        } else {
            (0, 1, complex_charge)
        };
        assert_eq!(f64_pool.available.lock().unwrap().len(), f64_idle);
        assert_eq!(complex_pool.available.lock().unwrap().len(), complex_idle);
        let (now, _, admissions, rejections, evictions) = budget.snapshot();
        assert_eq!(now, retained);
        assert_eq!(admissions, (window + 1) * CALLS);
        assert_eq!((rejections, evictions), (0, window));
    }
}

#[test]
fn lifo_small_return_keeps_one_large_bottom_workspace_charged() {
    let budget = Arc::new(WorkspaceBudget::new(usize::MAX));
    let pools = WorkspacePools::new(Arc::clone(&budget));
    let pool = pools.pool::<U1FusionRule, f64, Vec<f64>>();
    let mut first = pool.lease();
    let mut second = pool.lease();
    first.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(64));
    second.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(64));
    let large = first.workspace.as_ref().unwrap().retained_idle_bytes();
    first.commit_recycling();
    second.commit_recycling();
    drop(first);
    drop(second);

    let mut top = pool.lease();
    top.workspace = Some(NetworkExecutionWorkspace::with_test_slot_capacity(1));
    let small = top.workspace.as_ref().unwrap().retained_idle_bytes();
    top.commit_recycling();
    drop(top);
    assert_eq!(pool.available.lock().unwrap().len(), 2);
    assert_eq!(budget.snapshot().0, large + small);
}
