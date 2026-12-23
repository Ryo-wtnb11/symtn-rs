//! The cost of `Mixed` payloads on whole networks: one network call on
//! `Vec`, `CudaStorage` and `Mixed` payloads placed by a block-size rule.
//! The acceptance bound is `Mixed` placed all on the Host within 1.1× of
//! `Vec`, and placed all on one GPU within 1.1× of `CudaStorage`.
//!
//! Workloads: `heff` (U(1), SU(2)) and `peps` (fZ2 ⊠ U(1)) of
//! `tests/support/network_fixtures.rs`; block sizes differ, so the threshold
//! rule splits them.
//!
//! Rules: `vec` (Host storage, CPU engine), `cuda` (`CudaStorage`, ordinal
//! 0), and `Mixed` placed per operand block: `mixed-T=t` puts blocks with
//! `rows·cols ≥ t` on `Cuda(0)` and the rest on the Host. `mixed-all-host`
//! is `t = ∞`, `mixed-all-gpu` is `t = 0`, and the intermediate `t` are the
//! 25/50/75 % quantiles of all operand block sizes. `two-gpu-alternate[-T=t]`
//! alternates the large blocks over `Cuda(0)` and `Cuda(1)`. Intermediates
//! follow the library's site rule.
//!
//! Measurement protocol: `tests/support/bench_protocol.rs` (a row is one
//! fixture; its cells are every rule on the full fixture and on its
//! degeneracy-1 twin; each clear drops the structure caches and the plan
//! cache with its idle workspaces).
//! `--row WORKLOAD:D` (`heff-u1`, `heff-su2` or `peps-fz2u1`; `D` or `χ`)
//! selects the process's one row. `--min-reps`, `--max-reps` and
//! `--budget-ms` bound one round's window; `--rule-order reverse`
//! (validation only) reverses the cells of a row. H2D/D2H bytes are per
//! warm call. A
//! CUDA or Mixed call is followed inside the timed region by a completion
//! barrier on each GPU it uses (`norm` of a one-element tensor on that
//! engine, as `symtn/benches/hetero_overlap.rs`).
//!
//! `plan_us` (measured here, with no production hook): the warm median of
//! the same rule on the same structure at degeneracy 1, each block on the
//! device the full fixture's rule gave its index. The payload work vanishes
//! there, so on `vec` it is the per-call planning (the network's steps'
//! route planning, staging and caches) and `mixed-all-host − vec` is the
//! Mixed restriction metadata; on GPU rules it also holds launch latency.
//! The route planner alone is not reachable from outside the crates.
//!
//! Timings are evidence, never a CI gate. Run on a CUDA host with
//! `cargo bench -p symtn-network --bench hetero_l5d --features cuda --
//! --row heff-u1:64`; `--gpus 0` runs the `vec` and `mixed-all-host` rows without a device.

#[path = "../../tests/support/bench_protocol.rs"]
mod bench_protocol;
#[path = "../../tests/support/network_fixtures.rs"]
mod network_fixtures;
#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::sector::charge;
use symtn_core as sector_types;

use std::{hint::black_box, time::Duration};

use bench_protocol::{diagnostics, run_row, timed, Call, Hooks, Limits, RuleOrder, ROUNDS};

use network_fixtures::{
    self as fx, heff_network, peps_network, Fz2U1, HEFF_OPERANDS, PEPS_OPERANDS,
};
use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::U1FusionRule;
use symtn::typed::{
    CpuEngine, CudaDeviceId, CudaEngine, CudaStorage, GradedSpace, HeteroEngine, Pool, Runtime,
    TensorMap,
};
use symtn_network::plan_cache;

struct Config {
    threads: usize,
    gpus: usize,
    /// The workload and its `D` (`χ` for `peps`).
    row: (String, usize),
    limits: Limits,
    rule_order: RuleOrder,
}

fn parse_config() -> Config {
    let mut config = Config {
        threads: 1,
        gpus: 1,
        row: (String::new(), 0),
        limits: Limits {
            min_reps: 5,
            max_reps: 50,
            budget: Duration::from_millis(2000) / ROUNDS as u32,
        },
        rule_order: RuleOrder::Forward,
    };
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--threads" => config.threads = value.parse().unwrap(),
            "--gpus" => config.gpus = value.parse().unwrap(),
            "--row" => {
                let (workload, d) = value.split_once(':').expect("--row is WORKLOAD:D");
                config.row = (workload.into(), d.parse().unwrap());
            }
            "--min-reps" => config.limits.min_reps = value.parse().unwrap(),
            "--max-reps" => config.limits.max_reps = value.parse().unwrap(),
            "--budget-ms" => config.limits.budget = Duration::from_millis(value.parse().unwrap()),
            "--rule-order" => config.rule_order = RuleOrder::parse(&value),
            _ => panic!("unknown flag {flag}"),
        }
    }
    let limits = &config.limits;
    assert!(limits.min_reps >= 1 && limits.max_reps >= limits.min_reps);
    let cpus = bench_protocol::affinity_cpus();
    assert!(
        config.threads <= cpus,
        "--threads {} exceeds the {cpus} CPUs of the affinity mask",
        config.threads
    );
    assert!(config.gpus <= 2, "--gpus is 0, 1 or 2");
    assert!(!config.row.0.is_empty(), "--row WORKLOAD:D is required");
    config
}

struct Ctx {
    hx: HeteroEngine,
    runtime: Runtime,
    /// One one-element tensor per GPU, the completion barrier's operand.
    tiny: Vec<TensorMap<U1FusionRule, f64, CudaStorage<f64>>>,
}

impl Ctx {
    fn new(config: &Config) -> Self {
        let cpu = if config.threads == 1 {
            CpuEngine::serial()
        } else {
            CpuEngine::new(Pool::builder().threads(config.threads).build().unwrap())
        };
        let cuda: Vec<_> = (0..config.gpus)
            .map(|ordinal| CudaEngine::open(CudaDeviceId::from_ordinal(ordinal as u32)).unwrap())
            .collect();
        let mut hx = HeteroEngine::new(cpu, cuda).unwrap();
        let runtime = Runtime::new();
        let leg = GradedSpace::new(U1FusionRule, [(charge(0), 1)]).unwrap();
        let tiny = (0..config.gpus)
            .map(|ordinal| {
                TensorMap::<U1FusionRule, f64>::rand_with_seed(
                    hx.cpu_mut(),
                    &runtime,
                    [&leg],
                    [&leg],
                    1,
                )
                .unwrap()
                .place(hx.cuda_mut(ordinal).unwrap())
                .unwrap()
            })
            .collect();
        Self { hx, runtime, tiny }
    }

    fn cuda(&mut self) -> &mut CudaEngine {
        self.hx.cuda_mut(0).unwrap()
    }

    /// Waits for the first `gpus` engines' submitted work.
    fn barrier(&mut self, gpus: usize) {
        for ordinal in 0..gpus {
            let cuda = self.hx.cuda_mut(ordinal).unwrap();
            black_box(self.tiny[ordinal].norm(cuda).unwrap());
        }
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Vec,
    Cuda,
    /// Blocks with `rows·cols ≥ threshold` on a GPU, the rest on the Host;
    /// `two` alternates those blocks over two GPUs.
    Split {
        threshold: usize,
        two: bool,
    },
}

impl Rule {
    fn gpus(self) -> usize {
        match self {
            Rule::Vec => 0,
            Rule::Cuda => 1,
            Rule::Split { threshold, two } => match (threshold, two) {
                (usize::MAX, _) => 0,
                (_, false) => 1,
                (_, true) => 2,
            },
        }
    }
}

/// The rules of one fixture, labelled; `sizes` are all its operands' block
/// sizes.
fn rules(config: &Config, sizes: &[usize]) -> Vec<(String, Rule)> {
    let mut sorted = sizes.to_vec();
    sorted.sort_unstable();
    let (smallest, largest) = (sorted[0], sorted[sorted.len() - 1]);
    let mut quantiles: Vec<usize> = [1, 2, 3]
        .iter()
        .map(|q| sorted[sorted.len() * q / 4])
        .filter(|&t| t > smallest && t <= largest)
        .collect();
    quantiles.dedup();
    let split = |threshold, two| Rule::Split { threshold, two };
    let mut out = vec![
        ("vec".to_string(), Rule::Vec),
        ("mixed-all-host".to_string(), split(usize::MAX, false)),
    ];
    if config.gpus >= 1 {
        out.push(("cuda".into(), Rule::Cuda));
        out.push(("mixed-all-gpu".into(), split(0, false)));
        out.extend(
            quantiles
                .iter()
                .map(|&t| (format!("mixed-T={t}"), split(t, false))),
        );
    }
    if config.gpus >= 2 {
        out.push(("two-gpu-alternate".into(), split(0, true)));
        out.extend(
            quantiles
                .iter()
                .map(|&t| (format!("two-gpu-alternate-T={t}"), split(t, true))),
        );
    }
    out
}

/// The device of each block of size `sizes[i]` under `rule`.
fn devices(sizes: &[usize], threshold: usize, two: bool) -> Vec<Device> {
    let mut large = 0;
    sizes
        .iter()
        .map(|&size| {
            if size < threshold {
                return Device::Host;
            }
            large += 1;
            Device::Cuda(if two { (large - 1) % 2 } else { 0 })
        })
        .collect()
}

/// Block sizes of each tensor, in block order.
fn block_sizes<R, D>(tensors: &[TensorMap<R, D>]) -> Vec<Vec<usize>>
where
    TensorMap<R, D>: Blocks,
{
    tensors.iter().map(Blocks::sizes).collect()
}

/// `TensorMap::blocks` sizes; a trait so `block_sizes` stays rule-generic
/// without restating the facade's bounds.
trait Blocks {
    fn sizes(&self) -> Vec<usize>;
}

macro_rules! impl_blocks {
    ($($rule:ty),*) => {$(
        impl Blocks for TensorMap<$rule, f64> {
            fn sizes(&self) -> Vec<usize> {
                self.blocks()
                    .unwrap()
                    .map(|(_, block)| block.rows() * block.cols())
                    .collect()
            }
        }
    )*};
}
impl_blocks!(U1FusionRule, su2::Su2Rule, Fz2U1);

/// The network's operands, `operands` indexing into `set`.
fn operand_refs<'a, T>(set: &'a [T], operands: &[usize]) -> Vec<&'a T> {
    operands.iter().map(|&i| &set[i]).collect()
}

/// `$network` over `$operands` (indices into the fixture) on every rule;
/// `$full` and `$unit` are the fixture and its degeneracy-1 twin. Every
/// cell's operands are placed before the row runs.
macro_rules! workload {
    ($ctx:ident, $config:ident, $name:expr, $sym:expr, $d:expr, $network:expr, $operands:expr, $full:expr, $unit:expr) => {{
        let (network, operands, full, unit) = (&$network, $operands, $full, $unit);
        let sizes = block_sizes(&full);
        let all: Vec<usize> = sizes.iter().flatten().copied().collect();
        let rules = rules($config, &all);
        let sets = [&full, &unit];
        let (mut cuda_sets, mut mixed_sets) = (Vec::new(), Vec::new());
        for (_, rule) in &rules {
            for set in sets {
                match *rule {
                    Rule::Vec => {}
                    Rule::Cuda => cuda_sets.push(
                        set.iter()
                            .map(|t| t.place($ctx.cuda()).unwrap())
                            .collect::<Vec<_>>(),
                    ),
                    Rule::Split { threshold, two } => mixed_sets.push(
                        set.iter()
                            .zip(&sizes)
                            .map(|(t, s)| {
                                let map = devices(s, threshold, two);
                                t.place(&mut $ctx.hx.by(|b| map[b.index])).unwrap()
                            })
                            .collect::<Vec<_>>(),
                    ),
                }
            }
        }
        let host_refs = sets.map(|set| operand_refs(set, &operands));
        let cuda_refs: Vec<_> = cuda_sets
            .iter()
            .map(|set| operand_refs(set, &operands))
            .collect();
        let mixed_refs: Vec<_> = mixed_sets
            .iter()
            .map(|set| operand_refs(set, &operands))
            .collect();
        let (mut cuda_refs, mut mixed_refs) = (cuda_refs.iter(), mixed_refs.iter());
        let mut cells: Vec<Call<'_, Ctx>> = Vec::with_capacity(2 * rules.len());
        for (_, rule) in &rules {
            let gpus = rule.gpus();
            let barrier = move |c: &mut Ctx| c.barrier(gpus);
            for host in &host_refs {
                cells.push(match rule {
                    Rule::Vec => Box::new(move |c, out| {
                        out.push(timed(
                            c,
                            |c| network.contract(c.hx.cpu_mut(), host).unwrap(),
                            barrier,
                        ))
                    }),
                    Rule::Cuda => {
                        let refs = cuda_refs.next().unwrap();
                        Box::new(move |c, out| {
                            out.push(timed(
                                c,
                                |c| network.contract(c.cuda(), refs).unwrap(),
                                barrier,
                            ))
                        })
                    }
                    Rule::Split { .. } => {
                        let refs = mixed_refs.next().unwrap();
                        Box::new(move |c, out| {
                            out.push(timed(
                                c,
                                |c| network.contract(&mut c.hx, refs).unwrap(),
                                barrier,
                            ))
                        })
                    }
                });
            }
        }
        let measured = run_row(
            $ctx,
            &$config.limits,
            &HOOKS,
            $config.rule_order,
            &mut cells,
        );
        drop(cells);
        for ((label, _), pair) in rules.iter().zip(measured.chunks(2)) {
            let (warm, plan) = (&pair[0], &pair[1]);
            let stats = &warm.columns[0];
            println!(
                "{},{},{},{label},{},{:.1},{:.1},{:.1},{},{},{},{:.1},{:.1},{:.1}{}",
                $name,
                $sym,
                $d,
                $config.threads,
                warm.cold_us[0],
                stats.median_us,
                stats.min_us,
                stats.reps,
                warm.bytes[0],
                warm.bytes[1],
                plan.columns[0].median_us,
                stats.round_lo_us,
                stats.round_hi_us,
                diagnostics(stats, warm),
            );
        }
    }};
}

/// Each clear drops the structure caches and the process's plan cache; the
/// next call of a dropped plan builds a new workspace, since an engine's idle
/// workspace serves only the plan it was made for. Windows read the
/// process-global transfer counters.
const HOOKS: Hooks<Ctx> = Hooks {
    clear: |_| {
        symtn::cache::clear();
        plan_cache::clear();
    },
    window_start: reset_cuda_transfer_stats,
    window_end: || {
        let moved = cuda_transfer_stats();
        [moved.h2d_bytes, moved.d2h_bytes]
    },
};

fn main() {
    let config = &parse_config();
    let ctx = &mut Ctx::new(config);
    bench_protocol::prime(ctx.hx.cpu_mut());
    ctx.barrier(config.gpus);
    let movement = bench_protocol::movement(ctx.hx.cpu_mut());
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
        "# hetero_l5d: cpu_threads={} provider=cpu-faer dtype=f64 gpus={} build={} \
         min_reps={} max_reps={} budget_ms={}",
        config.threads,
        config.gpus,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        config.limits.min_reps,
        config.limits.max_reps,
        config.limits.budget.as_millis(),
    );
    println!("# plan_us = warm median of the same rule at degeneracy 1; bytes per warm call");
    println!(
        "workload,sym,D,rule,threads,cold_us,median_us,min_us,reps,h2d_bytes,d2h_bytes,plan_us,\
         round_lo_us,round_hi_us,{}",
        bench_protocol::DIAGNOSTICS
    );
    match workload {
        "heff-u1" => heff_u1(ctx, config, d),
        "heff-su2" => heff_su2(ctx, config, d),
        "peps-fz2u1" => peps_fz2u1(ctx, config, d),
        other => panic!("unknown workload {other}"),
    }
}
fn heff_u1(ctx: &mut Ctx, config: &Config, d: usize) {
    let (cpu, rt) = (ctx.hx.cpu_mut(), &ctx.runtime);
    let (full, unit) = (
        fx::heff_u1(cpu, rt, d, false),
        fx::heff_u1(cpu, rt, d, true),
    );
    workload!(
        ctx,
        config,
        "heff",
        "u1",
        d,
        heff_network(),
        HEFF_OPERANDS,
        full,
        unit
    );
}

fn heff_su2(ctx: &mut Ctx, config: &Config, d: usize) {
    let (cpu, rt) = (ctx.hx.cpu_mut(), &ctx.runtime);
    let (full, unit) = (
        fx::heff_su2(cpu, rt, d, false),
        fx::heff_su2(cpu, rt, d, true),
    );
    workload!(
        ctx,
        config,
        "heff",
        "su2",
        d,
        heff_network(),
        HEFF_OPERANDS,
        full,
        unit
    );
}

fn peps_fz2u1(ctx: &mut Ctx, config: &Config, chi: usize) {
    let (cpu, rt) = (ctx.hx.cpu_mut(), &ctx.runtime);
    let (full, unit) = (
        fx::peps_fz2u1(cpu, rt, chi, false),
        fx::peps_fz2u1(cpu, rt, chi, true),
    );
    workload!(
        ctx,
        config,
        "peps",
        "fz2u1",
        chi,
        peps_network(),
        PEPS_OPERANDS,
        full,
        unit
    );
}
