use super::Optimizer;
use super::{needs_replan, EngineWorkspaces, IdleWorkspace, Pooling, ReplanPolicy};
use crate::network::NetworkExecutionWorkspace;
use crate::{Network, TemporaryLabel};
use std::sync::Arc;
use symtn::sector::U1FusionRule;
use symtn::typed::Complex64;
use symtn::typed::{ContractSpec, GradedSpace, TensorMap};

/// Plan-cache state a metadata rejection must leave as it was: the process's
/// plan counters, the engine's workspace statistics, and the network
/// aliases.
#[derive(Debug, PartialEq)]
struct CacheState {
    stats: super::PlanCacheStats,
    workspaces: super::WorkspaceStats,
    aliases: usize,
}

fn cache_state(engine: &mut dyn symtn::typed::Engine) -> CacheState {
    CacheState {
        stats: super::stats(),
        workspaces: super::workspace_stats(engine),
        aliases: super::with_plan_cache(|_, cache| {
            cache
                .network_aliases
                .iter()
                .map(|(_, aliases)| aliases.len())
                .sum::<usize>()
        }),
    }
}

/// Runs the calling test alone in a child process: its assertions read the
/// process's plan cache, which concurrent sibling tests move.
fn isolated(test: &str) -> bool {
    crate::isolation::run_isolated_or_return(
        &format!("SYMTN_NETWORK_PLANCACHE_{}", test.to_uppercase()),
        &format!("plancache::tests::{test}"),
    )
}

type Call<'a> = &'a dyn Fn(&mut dyn symtn::typed::Engine) -> Result<(), String>;

/// `reject` is rejected on the plan-cache miss, topology-hit and
/// alias-hit paths of the `Network::contract` call that `accept` publishes,
/// leaving [`CacheState`] and `extra` (device transfers) unchanged, with
/// one error on every path, which is returned.
fn assert_rejected_before_the_lookup<X: PartialEq + std::fmt::Debug>(
    engine: &mut dyn symtn::typed::Engine,
    what: &str,
    accept: Call<'_>,
    reject: Call<'_>,
    extra: &dyn Fn() -> X,
) -> String {
    let clear_aliases = || super::with_plan_cache(|_, cache| cache.network_aliases.clear());
    let rejected = |engine: &mut dyn symtn::typed::Engine, path: &str| {
        let before = (cache_state(engine), extra());
        let error = reject(engine).expect_err(what);
        assert_eq!((cache_state(engine), extra()), before, "{what}: {path}");
        error
    };

    super::clear();
    let error = rejected(engine, "miss");
    assert_eq!(super::stats().entries, 0, "{what}");

    accept(engine).unwrap();
    clear_aliases();
    assert_eq!(cache_state(engine).aliases, 0, "{what}: setup");
    assert_eq!(
        rejected(engine, "topology hit"),
        error,
        "{what}: topology hit"
    );
    // Non-vacuity: the same site accepted is a topology hit, which
    // installs the alias the next rejection meets.
    let hits = super::stats().hits;
    accept(engine).unwrap();
    assert_eq!(super::stats().hits, hits + 1, "{what}");
    assert_eq!(cache_state(engine).aliases, 1, "{what}: alias");

    assert_eq!(rejected(engine, "alias hit"), error, "{what}: alias hit");
    let hits = super::stats().hits;
    accept(engine).unwrap();
    assert_eq!(super::stats().hits, hits + 1, "{what}");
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
    use symtn::sector::charge;
    let provider = Arc::new(U1FusionRule);
    let v = GradedSpace::new(Arc::clone(&provider), [(charge(0), 1), (charge(1), 1)]).unwrap();
    let w = GradedSpace::new(Arc::clone(&provider), [(charge(0), 2)]).unwrap();
    let v_dual = v.dual().unwrap();
    let x = GradedSpace::new(Arc::clone(&provider), [(charge(0), 1), (charge(1), 2)]).unwrap();
    // The sectors of `x*` with the degeneracies swapped, and the sectors
    // and degeneracies of `x*` on a leg that is not dual.
    let x_degeneracy = GradedSpace::new(Arc::clone(&provider), [(charge(0), 2), (charge(1), 1)])
        .unwrap()
        .dual()
        .unwrap();
    let x_flag =
        GradedSpace::new(Arc::clone(&provider), [(charge(0), 1), (charge(-1), 2)]).unwrap();
    let x_dual = x.dual().unwrap();
    // Oracle: the dualise-and-compare the preflight replaced.
    assert!(x_degeneracy != x_dual && x_flag != x_dual);
    assert_eq!(x_degeneracy.dim().unwrap(), x_dual.dim().unwrap());
    assert_eq!(x_flag.dim().unwrap(), x_dual.dim().unwrap());
    let p = GradedSpace::new(RealBraidingProbe::<true>, [(ProbeSector, 2)]).unwrap();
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
    let cached = super::get_or_plan_network(&pair_network(1), &tensors).unwrap();
    let engines = &mut symtn::typed::ExecContext::engines(engine);
    cached.execute(engines, &tensors).unwrap();
    let warm = super::workspace_stats(engines);
    assert_eq!(warm.idle_workspaces, 1, "a success recycles its lease");

    let failed = cached.execute_leased(engines, &tensors, |_, _, _, _| {
        Err(symtn::typed::Error::InvalidArgument(
            "injected fault".to_string(),
        ))
    });
    assert!(failed.is_err());
    let after = super::workspace_stats(engines);
    assert_eq!(after.idle_workspaces, 0, "the failed lease is quarantined");

    cached.execute(engines, &tensors).unwrap();
    let rebuilt = super::workspace_stats(engines);
    assert_eq!(
        rebuilt.workspaces_created,
        after.workspaces_created + 1,
        "the quarantined workspace is replaced, not resurrected"
    );
}

/// A panic inside a call drops the engine's checked-out workspaces: the
/// engine keeps nothing of them, and its next call is cold.
#[test]
fn a_panicking_execution_drops_the_engines_workspaces() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = symtn::typed::Runtime::new();
    let o = rejections(engine, &runtime);
    let tensors = [&o.a, &o.b];
    let cached = super::get_or_plan_network(&pair_network(1), &tensors).unwrap();
    let engines = &mut symtn::typed::ExecContext::engines(engine);
    cached.execute(engines, &tensors).unwrap();
    assert_eq!(super::workspace_stats(engines).idle_workspaces, 1);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = cached.execute_leased(engines, &tensors, |_, _, _, _| {
            panic!("injected workspace panic")
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(
        super::workspace_stats(engines),
        super::WorkspaceStats::default()
    );

    cached.execute(engines, &tensors).unwrap();
    let cold = super::workspace_stats(engines);
    assert_eq!((cold.workspaces_created, cold.workspace_reuses), (1, 0));
}

fn pair_network(split: usize) -> Network {
    Network::new(
        vec![vec!["i", "j"], vec!["j", "k"]],
        vec![false, false],
        vec![split, split],
        vec!["i", "k"],
        Some(1),
    )
    .unwrap()
}

/// A written `;` split that is not the tensor's codomain rank is
/// rejected before the plan-cache lookup on the miss, topology-hit and
/// alias-hit paths of the same `Network`, so the alias the accepted call
/// installed (keyed by the network, not the tensors) is never reached.
#[test]
fn a_mismatched_written_split_leaves_the_plan_cache_untouched_on_every_path() {
    if isolated("a_mismatched_written_split_leaves_the_plan_cache_untouched_on_every_path") {
        return;
    }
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
        let error = assert_rejected_before_the_lookup(engine, what, accept, reject, &none);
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
    if isolated("host_metadata_rejections_leave_the_plan_cache_untouched_on_every_path") {
        return;
    }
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
        let error = assert_rejected_before_the_lookup(engine, what, accept, reject, &none);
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
            ContractSpec::new(&[1], &[0], &[0], &[1]),
        )
        .unwrap_err()
        .to_string();
    let error = assert_rejected_before_the_lookup(
        engine,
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
/// Isolated: the plan counters and the transfer counters are process-wide.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn device_metadata_rejections_leave_state_untouched() {
    if isolated("device_metadata_rejections_leave_state_untouched") {
        return;
    }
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
        let error = assert_rejected_before_the_lookup(cuda, what, accept, reject, &transfers);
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

fn idle<W: std::any::Any + Send>(plan: u64, workspace: W, bytes: usize) -> IdleWorkspace {
    IdleWorkspace {
        plan,
        bytes,
        shell: 0,
        workspace: Box::new(workspace),
    }
}

fn workspace<D: symtn::typed::TensorScalar>(
    slots: usize,
) -> NetworkExecutionWorkspace<U1FusionRule, D> {
    NetworkExecutionWorkspace::with_test_slot_capacity(slots)
}

const UNBOUNDED: Pooling = Pooling {
    budget: usize::MAX,
    max_idle: usize::MAX,
};

/// A lease finds only its own plan's workspace of its own payload type.
#[test]
fn take_matches_plan_and_payload_type() {
    let mut kept = EngineWorkspaces::default();
    kept.park(idle(1, workspace::<f64>(8), 10), UNBOUNDED);
    kept.park(idle(1, workspace::<Complex64>(8), 20), UNBOUNDED);
    kept.park(idle(2, workspace::<f64>(8), 30), UNBOUNDED);
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, f64>>(3)
        .is_none());
    let taken = kept.take::<NetworkExecutionWorkspace<U1FusionRule, Complex64>>(1);
    assert_eq!(taken.unwrap().slot_capacity(), 8);
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, Complex64>>(1)
        .is_none());
    let stats = kept.stats();
    assert_eq!(
        (stats.idle_workspaces, stats.retained_workspace_bytes),
        (2, 40)
    );
}

/// One budget over every plan and payload type of the engine: a returning
/// workspace evicts the least recently parked ones until it fits, so which
/// plan parked first does not decide which one is kept; a workspace larger
/// than the whole budget, or any under a zero budget, is rejected.
#[test]
fn park_evicts_least_recently_parked_across_plans_and_types() {
    let pooling = Pooling {
        budget: 100,
        max_idle: usize::MAX,
    };
    let mut kept = EngineWorkspaces::default();
    kept.park(idle(1, workspace::<f64>(1), 60), pooling);
    kept.park(idle(2, workspace::<Complex64>(1), 30), pooling);
    // 60 + 30 + 40 > 100: the oldest (plan 1) goes, plan 2 stays.
    kept.park(idle(3, workspace::<f64>(1), 40), pooling);
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, f64>>(1)
        .is_none());
    let stats = kept.stats();
    assert_eq!(
        (
            stats.idle_workspaces,
            stats.retained_workspace_bytes,
            stats.peak_retained_workspace_bytes,
            stats.workspace_byte_admissions,
            stats.workspace_byte_evictions,
        ),
        (2, 70, 90, 3, 1)
    );

    kept.park(idle(4, workspace::<f64>(1), 101), pooling);
    kept.park(
        idle(5, workspace::<f64>(1), 1),
        Pooling {
            budget: 0,
            max_idle: usize::MAX,
        },
    );
    let stats = kept.stats();
    assert_eq!(stats.workspace_byte_rejections, 2);
    assert_eq!(
        stats.retained_workspace_bytes, 70,
        "a rejection evicts nothing"
    );
}

/// The entry bound and the engine store's shed evict the same way, least
/// recently parked first.
#[test]
fn entry_bound_and_store_shed_evict_the_oldest() {
    let mut kept = EngineWorkspaces::default();
    let two = Pooling {
        budget: usize::MAX,
        max_idle: 2,
    };
    for plan in 1..=3 {
        kept.park(idle(plan, workspace::<f64>(1), 10), two);
    }
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, f64>>(1)
        .is_none());
    assert_eq!(kept.stats().workspace_byte_evictions, 1);

    let charge = kept.charge();
    kept.shed(charge - 1);
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, f64>>(2)
        .is_none());
    assert!(kept
        .take::<NetworkExecutionWorkspace<U1FusionRule, f64>>(3)
        .is_some());
    assert_eq!(kept.stats().workspace_byte_evictions, 2);
}
