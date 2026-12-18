//! Contraction order against time: one network call on the same fixture
//! under the default greedy order and under given orders, the time of each
//! pairwise step of two given orders, and the time of the order search
//! itself.
//!
//! Workloads: `heff` (U(1), SU(2)) and `peps` (fZ2 ⊠ U(1)) of
//! `tests/support/network_fixtures.rs`, on the CPU engine (`cpu-faer`,
//! f64), and for `search` also `chain:T`, a synthetic matrix chain
//! `X1[a0,a1] X2[a1,a2] … XT[aT-1,aT] -> [a0,aT]` with bond dims cycling
//! 8, 16, 32 (labels only; no tensor is built).
//!
//! Orders are `(lhs, rhs)` tensor ids with step results appended (operand
//! ids `GL=0, M=1, M=2, GR=3, θ=4` for `heff`, `M=0, A=1, A†=2` for
//! `peps`). Every given order is run in written-order orientation (the side
//! holding the earlier written operand is the lhs), the orientation every
//! searching optimizer emits, so an arm differs from `G` in association
//! only.
//!
//! Arms, `--arm`:
//! - `G`: [`GreedyDenseOptimizer`] at the cell's dims (the default search).
//! - `S` (heff): sequential `(0,4)(5,1)(6,2)(7,3)`.
//! - `Q` (heff): `(M·M)` first, `(1,2)(0,4)(5,6)(3,7)`, run as
//!   `(1,2)(0,4)(6,5)(7,3)`.
//! - `Ka` (peps): `M·A` first, `(0,1)(3,2)`.
//! - `Kb` (peps): `A·A†` first, `(1,2)(0,3)`.
//! - `P` (heff): for `S` and `Q`, the subtree under each step `k` as its
//!   own network, with the same steps and the orientation the full schedule
//!   gives that intermediate, so it runs exactly that part of the full call
//!   (no production hook executes one step of a planned network). After the
//!   protocol rows a section `step,sym,D,order,k,lhs,rhs,subtree_us,self_us`
//!   gives `self_us` = the subtree minus its child subtrees.
//! - `search`: one cell per optimizer, each call one
//!   `DenseContractionOptimizer::optimize` on the IR and `DenseCostModel`
//!   that `Network::plan` builds for the full fixture (search only, no
//!   execution): `greedy` and, with feature `omeco`, `omeco-exact`
//!   (`OmecoOptimizer::Exhaustive`). A window is exactly
//!   `ceil(--plans / 3)` calls, so `reps` ≥ `--plans` (default 1000) and
//!   `median_us` is `search_us`.
//!
//! The order arms (`G` … `Kb`) run `Network::plan` once outside the timing
//! and time `PlannedNetwork::execute` with a caller-owned workspace that
//! every protocol clear resets, so `cold_us` is a cold workspace and cold
//! structure caches, not a search. Before the row, the arm's result on the
//! full fixture is checked against another order's (`G` for given orders,
//! `S`/`Ka` for `G`) within `32·sqrt(model_cost)·eps·‖reference‖`; a
//! mismatch panics.
//!
//! Measurement protocol: `tests/support/bench_protocol.rs`; `--row
//! WORKLOAD:D` (`heff-u1`, `heff-su2`, `peps-fz2u1` with `D` or `χ`, or
//! `chain:T`) selects the process's one row. Columns are `hetero_l5d`'s
//! (`h2d_bytes`, `d2h_bytes` are 0: Host only), with `rule` the cell
//! (`G`, `S`, … for the full fixture; `P:S:k`; `search:greedy`), `plan_us`
//! the same cell's warm median on the degeneracy-1 twin (empty for `P` and
//! `search`), and two trailing columns: `path` (the executed or returned
//! order) and `model_cost` (its `DenseCostModel` total).
//!
//! Each order and `P` row is preceded by a `# scratch` line: the engine's
//! retained scratch bytes after the row and its cold checkouts, shed and
//! dropped check-ins during the row (`symtn::scratch::engine_stats`), so a row
//! whose working set exceeds the engine's store limit shows it.
//!
//! `--store-limit-mib N` sets the engine's extension-store byte limit (the
//! bound of its kept scratch, `symtn::scratch`) to `N` MiB; without it the
//! engine keeps its default. The header prints the limit in effect.
//!
//! `--strategy auto|inner|outer|sequential|split:N` sets the CPU engine's
//! batch policy (`CpuEngine::set_batch_policy`), which network execution
//! follows; `auto` (the default) keeps the engine's own choice. The header
//! prints it.
//!
//! Timings are evidence, never a CI gate. Run
//! `cargo bench -p symtn-network --bench order_l0 --features omeco --
//! --arm S --row heff-u1:64 --threads 8`.

#[path = "../../tests/support/bench_protocol.rs"]
mod bench_protocol;
#[path = "../../tests/support/network_fixtures.rs"]
mod network_fixtures;
#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

use bench_protocol::{diagnostics, run_row, timed, Call, Cell, Hooks, Limits, RuleOrder, ROUNDS};
use network_fixtures::{
    self as fx, heff_network, peps_network, PathOrder, HEFF_OPERANDS, PEPS_OPERANDS,
};
use symtn::typed::{CpuEngine, Pool, Runtime};
use symtn_network::{
    clear_plan_cache, ContractionStep, DenseContractionOptimizer, DenseCostModel, DenseTensorInfo,
    GreedyDenseOptimizer, Network, NetworkExecutionWorkspace, NetworkIR,
};
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy};
use tenferro_runtime::ExecutionEngine;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    G,
    S,
    Q,
    Ka,
    Kb,
    P,
    Search,
}

impl Arm {
    fn parse(raw: &str) -> Self {
        match raw {
            "G" => Self::G,
            "S" => Self::S,
            "Q" => Self::Q,
            "Ka" => Self::Ka,
            "Kb" => Self::Kb,
            "P" => Self::P,
            "search" => Self::Search,
            _ => panic!("--arm is G, S, Q, Ka, Kb, P or search"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::G => "G",
            Self::S => "S",
            Self::Q => "Q",
            Self::Ka => "Ka",
            Self::Kb => "Kb",
            Self::P => "P",
            Self::Search => "search",
        }
    }

    /// The given order, as written in the design; `None` for `G`.
    fn ids(self) -> Option<&'static [(usize, usize)]> {
        match self {
            Self::S => Some(&[(0, 4), (5, 1), (6, 2), (7, 3)]),
            Self::Q => Some(&[(1, 2), (0, 4), (5, 6), (3, 7)]),
            Self::Ka => Some(&[(0, 1), (3, 2)]),
            Self::Kb => Some(&[(1, 2), (0, 3)]),
            _ => None,
        }
    }
}

struct Config {
    threads: usize,
    arm: Arm,
    /// The workload and its `D` (`χ` for `peps`, `T` for `chain`).
    row: (String, usize),
    limits: Limits,
    rule_order: RuleOrder,
    plans: usize,
    /// The engine's extension-store byte limit in MiB; `None` keeps the
    /// engine's default.
    store_limit_mib: Option<usize>,
    /// `--strategy` as written and the batch strategy it names.
    strategy: (String, CpuBatchStrategy),
}

fn parse_strategy(value: &str) -> CpuBatchStrategy {
    match value {
        "auto" => CpuBatchStrategy::Auto,
        "inner" => CpuBatchStrategy::Inner,
        "outer" => CpuBatchStrategy::Outer,
        "sequential" => CpuBatchStrategy::Sequential,
        _ => CpuBatchStrategy::Split {
            lanes: value
                .strip_prefix("split:")
                .and_then(|lanes| lanes.parse().ok())
                .expect("--strategy is auto, inner, outer, sequential or split:N with N >= 1"),
        },
    }
}

fn parse_config() -> Config {
    let mut config = Config {
        threads: 1,
        arm: Arm::G,
        row: (String::new(), 0),
        limits: Limits {
            min_reps: 5,
            max_reps: 50,
            budget: Duration::from_millis(2000) / ROUNDS as u32,
        },
        rule_order: RuleOrder::Forward,
        plans: 1000,
        store_limit_mib: None,
        strategy: ("auto".into(), CpuBatchStrategy::Auto),
    };
    let mut arm = None;
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--threads" => config.threads = value.parse().unwrap(),
            "--arm" => arm = Some(Arm::parse(&value)),
            "--row" => {
                let (workload, d) = value.split_once(':').expect("--row is WORKLOAD:D");
                config.row = (workload.into(), d.parse().unwrap());
            }
            "--min-reps" => config.limits.min_reps = value.parse().unwrap(),
            "--max-reps" => config.limits.max_reps = value.parse().unwrap(),
            "--budget-ms" => config.limits.budget = Duration::from_millis(value.parse().unwrap()),
            "--rule-order" => config.rule_order = RuleOrder::parse(&value),
            "--plans" => config.plans = value.parse().unwrap(),
            "--store-limit-mib" => config.store_limit_mib = Some(value.parse().unwrap()),
            "--strategy" => config.strategy = (value.clone(), parse_strategy(&value)),
            _ => panic!("unknown flag {flag}"),
        }
    }
    config.arm = arm.expect("--arm is required");
    if config.arm == Arm::Search {
        let per_round = config.plans.div_ceil(ROUNDS);
        config.limits.min_reps = per_round;
        config.limits.max_reps = per_round;
    }
    let limits = &config.limits;
    assert!(limits.min_reps >= 1 && limits.max_reps >= limits.min_reps);
    let cpus = bench_protocol::affinity_cpus();
    assert!(
        config.threads <= cpus,
        "--threads {} exceeds the {cpus} CPUs of the affinity mask",
        config.threads
    );
    assert!(!config.row.0.is_empty(), "--row WORKLOAD:D is required");
    let heff = config.row.0.starts_with("heff-");
    let fits = match config.arm {
        Arm::G => config.row.0 != "chain",
        Arm::S | Arm::Q | Arm::P => heff,
        Arm::Ka | Arm::Kb => config.row.0 == "peps-fz2u1",
        Arm::Search => true,
    };
    assert!(
        fits,
        "--arm {} does not apply to {}",
        config.arm.name(),
        config.row.0
    );
    config
}

struct Ctx {
    cpu: CpuEngine,
    runtime: Runtime,
}

/// Bumped by every protocol clear; a cell drops its workspace when it sees
/// a new value, as a clear drops the plan cache's idle workspaces.
static CLEARS: AtomicUsize = AtomicUsize::new(0);

/// Each clear drops the structure caches, the runtime's plan cache and
/// (through [`CLEARS`]) every cell's workspace. Host only: no transfers.
const HOOKS: Hooks<Ctx> = Hooks {
    clear: |c| {
        CLEARS.fetch_add(1, Relaxed);
        symtn::cache::clear();
        clear_plan_cache(&c.runtime);
    },
    window_start: || {},
    window_end: || [0, 0],
};

/// `ids` in written-order orientation: the side holding the earlier written
/// operand becomes the lhs (`PairOrientation::WrittenOrder`).
fn written_order(n: usize, ids: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut first: Vec<usize> = (0..n).collect();
    ids.iter()
        .map(|&(l, r)| {
            first.push(first[l].min(first[r]));
            if first[r] < first[l] {
                (r, l)
            } else {
                (l, r)
            }
        })
        .collect()
}

/// Records the IR and cost model `Network::plan` searches on, then answers
/// with greedy's order.
#[derive(Default)]
struct Capture(RefCell<Option<(NetworkIR, DenseCostModel)>>);

impl DenseContractionOptimizer for Capture {
    fn optimize(
        &self,
        ir: &NetworkIR,
        cost: &DenseCostModel,
    ) -> symtn_network::Result<Vec<ContractionStep>> {
        *self.0.borrow_mut() = Some((ir.clone(), cost.clone()));
        GreedyDenseOptimizer.optimize(ir, cost)
    }
}

fn step_ids(steps: &[ContractionStep]) -> Vec<(usize, usize)> {
    steps
        .iter()
        .map(|s| (s.lhs().index(), s.rhs().index()))
        .collect()
}

fn ids_text(ids: &[(usize, usize)]) -> String {
    ids.iter().map(|(l, r)| format!("({l},{r})")).collect()
}

fn model_cost(steps: &[ContractionStep]) -> usize {
    steps
        .iter()
        .map(ContractionStep::cost)
        .fold(0, usize::saturating_add)
}

/// One protocol CSV row.
#[allow(clippy::too_many_arguments)]
fn print_row(
    row: (&str, &str, usize),
    rule: &str,
    threads: usize,
    warm: &Cell,
    plan_us: Option<f64>,
    path: &str,
    cost: usize,
) {
    let stats = &warm.columns[0];
    println!(
        "{},{},{},{rule},{threads},{:.1},{:.1},{:.1},{},0,0,{},{:.1},{:.1}{},{path},{cost}",
        row.0,
        row.1,
        row.2,
        warm.cold_us[0],
        stats.median_us,
        stats.min_us,
        stats.reps,
        plan_us.map_or(String::new(), |us| format!("{us:.1}")),
        stats.round_lo_us,
        stats.round_hi_us,
        diagnostics(stats, warm),
    );
}

/// One `# scratch` line: the engine's retained scratch bytes after the row,
/// and its cold checkouts, shed and dropped check-ins during the row (cold
/// and warm calls of every cell), from `symtn::scratch::engine_stats`.
fn print_scratch(cpu: &mut CpuEngine, before: symtn::scratch::ScratchStats) {
    let after = symtn::scratch::engine_stats(cpu);
    println!(
        "# scratch: retained_bytes={} cold_checkouts={} shed_checkins={} dropped_checkins={}",
        after.retained_bytes,
        after.cold_checkouts - before.cold_checkouts,
        after.shed_checkins - before.shed_checkins,
        after.dropped_checkins - before.dropped_checkins,
    );
}

/// A timed `planned.execute` on `refs` whose workspace every clear resets.
macro_rules! execute_cell {
    ($planned:expr, $refs:expr) => {{
        let (planned, refs) = ($planned, $refs);
        let mut ws = NetworkExecutionWorkspace::default();
        let mut seen = None;
        Box::new(move |c: &mut Ctx, out: &mut Vec<f64>| {
            let now = CLEARS.load(Relaxed);
            if seen != Some(now) {
                ws = NetworkExecutionWorkspace::default();
                seen = Some(now);
            }
            out.push(timed(
                c,
                |c| planned.execute(&mut c.cpu, refs, &mut ws).unwrap(),
                |_| {},
            ))
        }) as Call<'_, Ctx>
    }};
}

/// Arms `G` … `Kb`: the arm's order on the full fixture and on its twin,
/// after the correctness check against `$reference`'s order.
macro_rules! order_arm {
    ($ctx:ident, $config:ident, $row:expr, $network:expr, $operands:expr, $full:expr, $unit:expr, $reference:expr) => {{
        let (network, full, unit) = (&$network, $full, $unit);
        let n = $operands.len();
        let refs = [&full, &unit].map(|set| $operands.map(|i| &set[i]));
        let plan = |set: &[_], arm: Arm| match arm.ids() {
            None => network.plan(set, &GreedyDenseOptimizer).unwrap(),
            Some(ids) => network
                .plan(set, &PathOrder(written_order(n, ids)))
                .unwrap(),
        };
        let planned = [plan(&refs[0], $config.arm), plan(&refs[1], $config.arm)];
        let reference = if $config.arm == Arm::G {
            $reference
        } else {
            Arm::G
        };
        let check = plan(&refs[0], reference);
        let mut ws = NetworkExecutionWorkspace::default();
        let got = planned[0]
            .execute(&mut $ctx.cpu, &refs[0], &mut ws)
            .unwrap();
        let mut ws = NetworkExecutionWorkspace::default();
        let want = check.execute(&mut $ctx.cpu, &refs[0], &mut ws).unwrap();
        let error = got
            .axpby(&mut $ctx.cpu, 1.0, &want, -1.0)
            .unwrap()
            .norm(&mut $ctx.cpu, 2.0)
            .unwrap();
        let scale = want.norm(&mut $ctx.cpu, 2.0).unwrap();
        let terms = model_cost(check.plan().steps());
        let bound = 32.0 * (terms.max(1) as f64).sqrt() * f64::EPSILON * scale.max(1.0);
        assert!(
            error <= bound,
            "{} against {}: error {error:e} > {bound:e}",
            $config.arm.name(),
            reference.name()
        );
        println!(
            "# check {} against {} ({}): error={error:.3e} bound={bound:.3e} norm={scale:.6e}",
            $config.arm.name(),
            reference.name(),
            ids_text(&step_ids(check.plan().steps())),
        );
        let mut cells: Vec<Call<'_, Ctx>> = planned
            .iter()
            .zip(&refs)
            .map(|(planned, refs)| execute_cell!(planned, refs))
            .collect();
        let scratch = symtn::scratch::engine_stats(&mut $ctx.cpu);
        let measured = run_row(
            $ctx,
            &$config.limits,
            &HOOKS,
            $config.rule_order,
            &mut cells,
        );
        drop(cells);
        print_scratch(&mut $ctx.cpu, scratch);
        let steps = planned[0].plan().steps();
        print_row(
            $row,
            $config.arm.name(),
            $config.threads,
            &measured[0],
            Some(measured[1].columns[0].median_us),
            &ids_text(&step_ids(steps)),
            model_cost(steps),
        );
    }};
}

/// The labels of every heff operand in written order, its codomain splits,
/// and the output with its split (`heff_network`).
const HEFF_INPUTS: [&[&str]; 5] = [
    &["a'", "w1", "a"],
    &["s1'", "w2", "w1", "s1"],
    &["s2'", "w3", "w2", "s2"],
    &["b", "w3", "b'"],
    &["a", "s1", "s2", "b"],
];
const HEFF_SPLITS: [usize; 5] = [2, 2, 2, 1, 3];
const HEFF_OUTPUT: [&str; 4] = ["a'", "s1'", "s2'", "b'"];
const HEFF_OUTPUT_SPLIT: usize = 3;

/// Open legs of a pairwise step: lhs-only, then rhs-only
/// (`stepflow::pair_result_labels`).
fn pair_labels(lhs: &[&'static str], rhs: &[&'static str]) -> Vec<&'static str> {
    let mut out: Vec<_> = lhs.iter().filter(|l| !rhs.contains(l)).copied().collect();
    out.extend(rhs.iter().filter(|r| !lhs.contains(r)).copied());
    out
}

/// The subtree of heff order `ids` under step `k` as its own network: its
/// leaves (ascending operand ids), its steps renumbered, and as output the
/// intermediate in the orientation the full plan's schedule gives it
/// (`network::schedule::compile_schedule` with `next_use_axes`), so the
/// subtree runs the same steps with no final permute.
fn heff_subtree(ids: &[(usize, usize)], k: usize) -> (Network, Vec<usize>, Vec<(usize, usize)>) {
    let n = HEFF_INPUTS.len();
    // Unoriented (`planned_label_orders`) and oriented (`current_labels`).
    let mut planned: Vec<Vec<&'static str>> = HEFF_INPUTS.iter().map(|l| l.to_vec()).collect();
    for &(l, r) in ids {
        let labels = pair_labels(&planned[l], &planned[r]);
        planned.push(labels);
    }
    let mut current = planned[..n].to_vec();
    let mut split = HEFF_SPLITS.to_vec();
    for (j, &(l, r)) in ids.iter().enumerate() {
        let result = pair_labels(&current[l], &current[r]);
        let consumer = ids.iter().find_map(|&(cl, cr)| {
            (cl == n + j)
                .then_some((cr, true))
                .or((cr == n + j).then_some((cl, false)))
        });
        let (oriented, codomain) = match consumer {
            Some((sibling, is_lhs)) => {
                let sib = &planned[sibling];
                let open: Vec<_> = result
                    .iter()
                    .filter(|x| !sib.contains(x))
                    .copied()
                    .collect();
                if is_lhs {
                    let contracted = result.iter().filter(|x| sib.contains(x)).copied();
                    let c = open.len();
                    (open.into_iter().chain(contracted).collect(), c)
                } else {
                    let contracted: Vec<_> =
                        sib.iter().filter(|x| result.contains(x)).copied().collect();
                    let c = contracted.len();
                    ([contracted, open].concat(), c)
                }
            }
            None => (HEFF_OUTPUT.to_vec(), HEFF_OUTPUT_SPLIT),
        };
        current.push(oriented);
        split.push(codomain);
    }
    let mut inside = vec![false; n + ids.len()];
    inside[n + k] = true;
    for j in (0..=k).rev() {
        if inside[n + j] {
            inside[ids[j].0] = true;
            inside[ids[j].1] = true;
        }
    }
    let leaves: Vec<usize> = (0..n).filter(|&i| inside[i]).collect();
    let steps: Vec<usize> = (0..=k).filter(|&j| inside[n + j]).collect();
    let renumber = |id: usize| {
        if id < n {
            leaves.iter().position(|&x| x == id).unwrap()
        } else {
            leaves.len() + steps.iter().position(|&j| n + j == id).unwrap()
        }
    };
    let sub_ids = steps
        .iter()
        .map(|&j| (renumber(ids[j].0), renumber(ids[j].1)))
        .collect();
    let network = Network::new(
        leaves.iter().map(|&i| HEFF_INPUTS[i].to_vec()),
        leaves.iter().map(|_| false),
        leaves.iter().map(|&i| HEFF_SPLITS[i]),
        current[n + k].clone(),
        Some(split[n + k]),
    )
    .unwrap();
    (network, leaves, sub_ids)
}

/// Arm `P`: every step's subtree of `S` and `Q` as one cell of the row.
macro_rules! step_arm {
    ($ctx:ident, $config:ident, $row:expr, $full:expr) => {{
        let full = $full;
        let n = HEFF_OPERANDS.len();
        let refs = HEFF_OPERANDS.map(|i| &full[i]);
        let orders: Vec<(Arm, Vec<(usize, usize)>)> = [Arm::S, Arm::Q]
            .map(|arm| (arm, written_order(n, arm.ids().unwrap())))
            .into();
        let subtrees: Vec<_> = orders
            .iter()
            .flat_map(|(arm, ids)| {
                (0..ids.len()).map(move |k| {
                    let (sub, leaves, sub_ids) = heff_subtree(ids, k);
                    let sub_refs: Vec<_> = leaves.iter().map(|&i| refs[i]).collect();
                    let planned = sub.plan(&sub_refs, &PathOrder(sub_ids)).unwrap();
                    (*arm, k, planned, sub_refs)
                })
            })
            .collect();
        let mut cells: Vec<Call<'_, Ctx>> = subtrees
            .iter()
            .map(|(_, _, planned, sub_refs)| execute_cell!(planned, sub_refs))
            .collect();
        let scratch = symtn::scratch::engine_stats(&mut $ctx.cpu);
        let measured = run_row(
            $ctx,
            &$config.limits,
            &HOOKS,
            $config.rule_order,
            &mut cells,
        );
        drop(cells);
        print_scratch(&mut $ctx.cpu, scratch);
        for ((arm, k, planned, _), warm) in subtrees.iter().zip(&measured) {
            let steps = planned.plan().steps();
            print_row(
                $row,
                &format!("P:{}:{}", arm.name(), k + 1),
                $config.threads,
                warm,
                None,
                &ids_text(&step_ids(steps)),
                model_cost(steps),
            );
        }
        println!("step,sym,D,order,k,lhs,rhs,subtree_us,self_us");
        let us: Vec<f64> = measured.iter().map(|m| m.columns[0].median_us).collect();
        let mut at = 0;
        for (arm, ids) in &orders {
            for (k, &(l, r)) in ids.iter().enumerate() {
                let children: f64 = [l, r]
                    .iter()
                    .filter(|&&x| x >= n)
                    .map(|&x| us[at + x - n])
                    .sum();
                println!(
                    "step,{},{},{},{},{l},{r},{:.1},{:.1}",
                    $row.1,
                    $row.2,
                    arm.name(),
                    k + 1,
                    us[at + k],
                    us[at + k] - children,
                );
            }
            at += ids.len();
        }
    }};
}

/// `X1[a0,a1] … XT[aT-1,aT] -> [a0,aT]`, bond `i` of dim `8 << (i % 3)`.
fn chain(t: usize) -> (NetworkIR, DenseCostModel) {
    let label = |i: usize| format!("a{i}");
    let ir = NetworkIR::from_labels(
        (0..t)
            .map(|i| vec![label(i).as_str().into(), label(i + 1).as_str().into()])
            .collect(),
        vec![label(0).as_str().into(), label(t).as_str().into()],
    )
    .unwrap();
    let dim = |i: usize| 8 << (i % 3);
    let infos: Vec<_> = (0..t)
        .map(|i| DenseTensorInfo::new(vec![dim(i), dim(i + 1)]))
        .collect();
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    (ir, cost)
}

/// Arm `search`: each optimizer's search on `ir` and `cost`.
fn search_arm(
    ctx: &mut Ctx,
    config: &Config,
    row: (&str, &str, usize),
    ir: &NetworkIR,
    cost: &DenseCostModel,
) {
    let optimizers: [(&str, Box<dyn DenseContractionOptimizer>); _] = [
        ("greedy", Box::new(GreedyDenseOptimizer)),
        #[cfg(feature = "omeco")]
        (
            "omeco-exact",
            Box::new(symtn_network::OmecoOptimizer::Exhaustive),
        ),
    ];
    #[cfg(not(feature = "omeco"))]
    println!("# search: omeco-exact needs feature omeco");
    let mut cells: Vec<Call<'_, Ctx>> = optimizers
        .iter()
        .map(|(_, optimizer)| {
            Box::new(move |c: &mut Ctx, out: &mut Vec<f64>| {
                out.push(timed(c, |_| optimizer.optimize(ir, cost).unwrap(), |_| {}))
            }) as Call<'_, Ctx>
        })
        .collect();
    let measured = run_row(ctx, &config.limits, &HOOKS, config.rule_order, &mut cells);
    drop(cells);
    for ((name, optimizer), warm) in optimizers.iter().zip(&measured) {
        let steps = optimizer.optimize(ir, cost).unwrap();
        print_row(
            row,
            &format!("search:{name}"),
            config.threads,
            warm,
            None,
            &ids_text(&step_ids(&steps)),
            model_cost(&steps),
        );
    }
}

/// The IR and cost model `network.plan` searches on for `tensors`.
macro_rules! captured {
    ($network:expr, $operands:expr, $full:expr) => {{
        let full = $full;
        let capture = Capture::default();
        $network
            .plan(&$operands.map(|i| &full[i]), &capture)
            .unwrap();
        capture.0.into_inner().unwrap()
    }};
}

fn main() {
    let config = &parse_config();
    let ctx = &mut Ctx {
        cpu: if config.threads == 1 {
            CpuEngine::serial()
        } else {
            CpuEngine::new(Pool::builder().threads(config.threads).build().unwrap())
        },
        runtime: Runtime::new(),
    };
    ctx.cpu
        .set_batch_policy(CpuBatchPolicy::new(config.strategy.1));
    if let Some(mib) = config.store_limit_mib {
        let bytes = NonZeroUsize::new(mib << 20).expect("--store-limit-mib is positive");
        let mut store = ctx.cpu.take_extension_caches();
        store.set_limits(store.limits().with_max_retained_bytes(bytes));
        ctx.cpu.restore_extension_caches(store);
    }
    let store_limit = {
        let store = ctx.cpu.take_extension_caches();
        let limit = store.limits().max_retained_bytes();
        ctx.cpu.restore_extension_caches(store);
        limit.map_or("none".into(), |bytes| bytes.get().to_string())
    };
    bench_protocol::prime(&mut ctx.cpu);
    let movement = bench_protocol::movement(&mut ctx.cpu);
    let (workload, d) = (config.row.0.as_str(), config.row.1);
    println!(
        "{}",
        bench_protocol::header(
            config.rule_order,
            movement,
            bench_protocol::affinity_cpus(),
            &format!("{workload}:{d}"),
        )
    );
    println!(
        "# order_l0: arm={} cpu_threads={} provider=cpu-faer dtype=f64 build={} omeco={} \
         min_reps={} max_reps={} budget_ms={} plans={} store_limit_bytes={store_limit} strategy={}",
        config.arm.name(),
        config.threads,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        cfg!(feature = "omeco"),
        config.limits.min_reps,
        config.limits.max_reps,
        config.limits.budget.as_millis(),
        config.plans,
        config.strategy.0,
    );
    println!(
        "# plan_us = warm median of the same order at degeneracy 1; search rows: median_us = search_us"
    );
    println!(
        "workload,sym,D,rule,threads,cold_us,median_us,min_us,reps,h2d_bytes,d2h_bytes,plan_us,\
         round_lo_us,round_hi_us,{},path,model_cost",
        bench_protocol::DIAGNOSTICS
    );
    let (cpu, rt) = (&mut ctx.cpu, &ctx.runtime);
    let arm = config.arm;
    match workload {
        "heff-u1" | "heff-su2" => {
            let sym = &workload[5..];
            let row = ("heff", sym, d);
            macro_rules! heff {
                ($build:path) => {{
                    let full = $build(cpu, rt, d, false);
                    match arm {
                        Arm::Search => {
                            let (ir, cost) = captured!(heff_network(), HEFF_OPERANDS, &full);
                            search_arm(ctx, config, row, &ir, &cost);
                        }
                        Arm::P => step_arm!(ctx, config, row, full),
                        _ => {
                            let unit = $build(cpu, rt, d, true);
                            order_arm!(
                                ctx,
                                config,
                                row,
                                heff_network(),
                                HEFF_OPERANDS,
                                full,
                                unit,
                                Arm::S
                            );
                        }
                    }
                }};
            }
            if sym == "u1" {
                heff!(fx::heff_u1)
            } else {
                heff!(fx::heff_su2)
            }
        }
        "peps-fz2u1" => {
            let row = ("peps", "fz2u1", d);
            let full = fx::peps_fz2u1(cpu, rt, d, false);
            if arm == Arm::Search {
                let (ir, cost) = captured!(peps_network(), PEPS_OPERANDS, &full);
                search_arm(ctx, config, row, &ir, &cost);
            } else {
                let unit = fx::peps_fz2u1(cpu, rt, d, true);
                order_arm!(
                    ctx,
                    config,
                    row,
                    peps_network(),
                    PEPS_OPERANDS,
                    full,
                    unit,
                    Arm::Ka
                );
            }
        }
        "chain" => {
            let (ir, cost) = chain(d);
            search_arm(ctx, config, ("chain", "-", d), &ir, &cost);
        }
        other => panic!("unknown workload {other}"),
    }
    assert!(bench_protocol::row_ran(), "--row matched nothing");
}
