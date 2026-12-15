//! The cost of `Mixed` payloads on whole networks: one network call on
//! `Vec`, `CudaStorage` and `Mixed` payloads placed by a block-size rule.
//! The acceptance bound is `Mixed` placed all on the Host within 1.1× of
//! `Vec`, and placed all on one GPU within 1.1× of `CudaStorage`.
//!
//! Workloads:
//! - `heff`: the two-site effective Hamiltonian applied to `θ`,
//!   `GL[a',w1;a] M[s1',w2;w1,s1] M[s2',w3;w2,s2] GR[b;w3,b'] θ[a,s1,s2;b]`,
//!   over U(1) (spin-½ `P = {±1}`, Heisenberg MPO bond `W = {0:3, ±2:1}`,
//!   `V` charges −4..4) and SU(2) (`P = ½`, `W = {0:2, 1:1}`, `V` spins
//!   0..3). `D` is `V`'s total reduced dimension (multiplets for SU(2)),
//!   spread over the sectors with weight
//!   `exp(−x²/8)`, so block sizes differ and the threshold rule splits them.
//! - `peps`: one boundary-MPS absorption step of a fZ2 ⊠ U(1) PEPS column,
//!   `M[cl,u;u2,cr] A[d,r,p;l,u] A†[d2,r2,p;l2,u2]`, PEPS bond
//!   `Vp = {(0,0):2, (1,±1):1}`, `P = {(0,0):1, (1,1):1}`; `D` is the
//!   boundary bond `χ`, spread over charges −3..3 (parity = charge mod 2).
//!
//! The random fill is a timing fixture, not a physical state: the
//! structure (sectors, block sizes, contraction order) is what is measured.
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
//! `--min-reps`, `--max-reps` and `--budget-ms` bound one round's window;
//! `--rule-order reverse` (validation only) reverses the cells of a row.
//! Rows run in `--workloads` order. H2D/D2H bytes are per warm call. A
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
//! `cargo bench -p symtn-network --bench hetero_l5d --features cuda`;
//! `--gpus 0` runs the `vec` and `mixed-all-host` rows without a device.

#[path = "../../tests/support/bench_protocol.rs"]
mod bench_protocol;
#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;

use std::{hint::black_box, sync::Arc, time::Duration};

use bench_protocol::{run_row, timed, Call, Hooks, Limits, RuleOrder, ROUNDS};

use su2::{su2_irrep, su2_rule};
use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, ProductFusionRule, ProductSector, U1FusionRule,
    U1Irrep,
};
use symtn::typed::{
    CpuEngine, CudaDeviceId, CudaEngine, CudaStorage, GradedSpace, HeteroEngine, Pool, Runtime,
    TensorMap,
};
use symtn_network::{clear_plan_cache, Network};

type Fz2U1 = ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

struct Config {
    threads: usize,
    gpus: usize,
    heff_d: Vec<usize>,
    peps_chi: Vec<usize>,
    workloads: Vec<String>,
    limits: Limits,
    rule_order: RuleOrder,
}

fn parse_list(raw: &str) -> Vec<usize> {
    raw.split(',').map(|x| x.parse().unwrap()).collect()
}

fn parse_config() -> Config {
    let mut config = Config {
        threads: 1,
        gpus: 1,
        heff_d: vec![64, 128, 256, 512, 1024],
        peps_chi: vec![16, 32, 64, 128],
        workloads: vec!["heff-u1".into(), "heff-su2".into(), "peps-fz2u1".into()],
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
            "--heff-d" => config.heff_d = parse_list(&value),
            "--peps-chi" => config.peps_chi = parse_list(&value),
            "--workloads" => config.workloads = value.split(',').map(String::from).collect(),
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
        let leg =
            GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 1)]).unwrap();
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
            black_box(self.tiny[ordinal].norm(cuda, 2.0).unwrap());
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
                "{},{},{},{label},{},{:.1},{:.1},{:.1},{},{},{},{:.1},{:.1},{:.1}",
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
            );
        }
    }};
}

/// Each clear drops the structure caches and the runtime's plan cache;
/// dropping a plan entry releases its idle workspaces and their budget
/// bytes. Windows read the process-global transfer counters.
const HOOKS: Hooks<Ctx> = Hooks {
    clear: |c| {
        symtn::cache::clear();
        clear_plan_cache(&c.runtime);
    },
    window_start: reset_cuda_transfer_stats,
    window_end: || {
        let moved = cuda_transfer_stats();
        [moved.h2d_bytes, moved.d2h_bytes]
    },
};

/// `GL[a',w1;a] M[s1',w2;w1,s1] M[s2',w3;w2,s2] GR[b;w3,b'] θ[a,s1,s2;b]`.
fn heff_network() -> Network {
    Network::new(
        [
            vec!["a'", "w1", "a"],
            vec!["s1'", "w2", "w1", "s1"],
            vec!["s2'", "w3", "w2", "s2"],
            vec!["b", "w3", "b'"],
            vec!["a", "s1", "s2", "b"],
        ],
        [false; 5],
        [2, 2, 2, 1, 3],
        ["a'", "s1'", "s2'", "b'"],
        Some(3),
    )
    .unwrap()
}

/// `M[cl,u;u2,cr] A[d,r,p;l,u] A†[d2,r2,p;l2,u2]`, flat labels of `A` as
/// passed.
fn peps_network() -> Network {
    Network::new(
        [
            vec!["cl", "u", "u2", "cr"],
            vec!["d", "r", "p", "l", "u"],
            vec!["d2", "r2", "p", "l2", "u2"],
        ],
        [false, false, true],
        [2, 3, 3],
        ["cl", "l", "l2", "d", "d2", "cr", "r", "r2"],
        Some(5),
    )
    .unwrap()
}

/// Degeneracies summing to about `total` over `labels`, weight
/// `exp(−x²/8)`; all 1 when `unit`.
fn spread<S>(labels: &[(i32, S)], total: usize, unit: bool) -> Vec<(S, usize)>
where
    S: Clone,
{
    let weight = |x: i32| (-(x * x) as f64 / 8.0).exp();
    let sum: f64 = labels.iter().map(|(x, _)| weight(*x)).sum();
    labels
        .iter()
        .map(|(x, s)| {
            let deg = if unit {
                1
            } else {
                ((total as f64 * weight(*x) / sum).round() as usize).max(1)
            };
            (s.clone(), deg)
        })
        .collect()
}

/// `[GL, M, GR, θ]` on bond `v`, physical `p`, MPO bond `w`.
fn heff_tensors<R>(
    ctx: &mut Ctx,
    v: &GradedSpace<R>,
    p: &GradedSpace<R>,
    w: &GradedSpace<R>,
) -> Vec<TensorMap<R, f64>>
where
    TensorMap<R, f64>: RandWithSeed<R>,
{
    let (cpu, rt) = (ctx.hx.cpu_mut(), &ctx.runtime);
    vec![
        TensorMap::rand(cpu, rt, &[v, w], &[v], 1),
        TensorMap::rand(cpu, rt, &[p, w], &[w, p], 2),
        TensorMap::rand(cpu, rt, &[v], &[w, v], 3),
        TensorMap::rand(cpu, rt, &[v, p, p], &[v], 4),
    ]
}

/// `rand_with_seed` over slices; a trait so the fixture builders stay
/// rule-generic without restating the facade's bounds.
trait RandWithSeed<R>: Sized {
    fn rand(
        cpu: &mut CpuEngine,
        rt: &Runtime,
        codomain: &[&GradedSpace<R>],
        domain: &[&GradedSpace<R>],
        seed: u64,
    ) -> Self;
}

macro_rules! impl_rand {
    ($($rule:ty),*) => {$(
        impl RandWithSeed<$rule> for TensorMap<$rule, f64> {
            fn rand(
                cpu: &mut CpuEngine,
                rt: &Runtime,
                codomain: &[&GradedSpace<$rule>],
                domain: &[&GradedSpace<$rule>],
                seed: u64,
            ) -> Self {
                TensorMap::rand_with_seed(
                    cpu,
                    rt,
                    codomain.iter().copied(),
                    domain.iter().copied(),
                    seed,
                )
                .unwrap()
            }
        }
    )*};
}
impl_rand!(U1FusionRule, su2::Su2Rule, Fz2U1);

fn main() {
    let config = &parse_config();
    let ctx = &mut Ctx::new(config);
    bench_protocol::prime(ctx.hx.cpu_mut());
    ctx.barrier(config.gpus);
    let movement = bench_protocol::movement(ctx.hx.cpu_mut());
    println!(
        "{}",
        bench_protocol::header(config.rule_order, movement, bench_protocol::affinity_cpus())
    );
    println!(
        "# hetero_l5d: cpu_threads={} provider=cpu-faer dtype=f64 gpus={} build={} \
         heff_d={:?} peps_chi={:?} min_reps={} max_reps={} budget_ms={}",
        config.threads,
        config.gpus,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        config.heff_d,
        config.peps_chi,
        config.limits.min_reps,
        config.limits.max_reps,
        config.limits.budget.as_millis(),
    );
    println!("# plan_us = warm median of the same rule at degeneracy 1; bytes per warm call");
    println!(
        "workload,sym,D,rule,threads,cold_us,median_us,min_us,reps,h2d_bytes,d2h_bytes,plan_us,\
         round_lo_us,round_hi_us"
    );
    for workload in &config.workloads {
        match workload.as_str() {
            "heff-u1" => heff_u1(ctx, config),
            "heff-su2" => heff_su2(ctx, config),
            "peps-fz2u1" => peps_fz2u1(ctx, config),
            other => panic!("unknown workload {other}"),
        }
    }
}

fn heff_u1(ctx: &mut Ctx, config: &Config) {
    let rule = Arc::new(U1FusionRule);
    let space =
        |pairs: Vec<(U1Irrep, usize)>| GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap();
    let q = |x: i32| U1Irrep::new(x).unwrap();
    let p = space(vec![(q(1), 1), (q(-1), 1)]);
    let w = space(vec![(q(0), 3), (q(2), 1), (q(-2), 1)]);
    let labels: Vec<_> = (-4..=4).map(|x| (x, q(x))).collect();
    for &d in &config.heff_d {
        let full = heff_tensors(ctx, &space(spread(&labels, d, false)), &p, &w);
        let unit = heff_tensors(ctx, &space(spread(&labels, d, true)), &p, &w);
        workload!(
            ctx,
            config,
            "heff",
            "u1",
            d,
            heff_network(),
            [0, 1, 1, 2, 3],
            full,
            unit
        );
    }
}

fn heff_su2(ctx: &mut Ctx, config: &Config) {
    let rule = Arc::new(su2_rule());
    let space = |pairs: Vec<(symtn::sector::LieIrrep, usize)>| {
        GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap()
    };
    let p = space(vec![(su2_irrep(1), 1)]);
    let w = space(vec![(su2_irrep(0), 2), (su2_irrep(2), 1)]);
    let labels: Vec<_> = (0..=6).map(|x| (x, su2_irrep(x as usize))).collect();
    for &d in &config.heff_d {
        let full = heff_tensors(ctx, &space(spread(&labels, d, false)), &p, &w);
        let unit = heff_tensors(ctx, &space(spread(&labels, d, true)), &p, &w);
        workload!(
            ctx,
            config,
            "heff",
            "su2",
            d,
            heff_network(),
            [0, 1, 1, 2, 3],
            full,
            unit
        );
    }
}

fn peps_fz2u1(ctx: &mut Ctx, config: &Config) {
    let rule = Arc::new(Fz2U1::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
    let s = |x: i32| {
        ProductSector::new(
            if x.rem_euclid(2) == 1 {
                FermionParityIrrep::ODD
            } else {
                FermionParityIrrep::EVEN
            },
            U1Irrep::new(x).unwrap(),
        )
    };
    let space = |pairs: Vec<(ProductSector<FermionParityIrrep, U1Irrep>, usize)>| {
        GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap()
    };
    let p = space(vec![(s(0), 1), (s(1), 1)]);
    let labels: Vec<_> = (-3..=3).map(|x| (x, s(x))).collect();
    for &chi in &config.peps_chi {
        let tensors = |unit: bool, ctx: &mut Ctx| {
            let x = space(spread(&labels, chi, unit));
            let vp = space(vec![
                (s(0), if unit { 1 } else { 2 }),
                (s(1), 1),
                (s(-1), 1),
            ]);
            let (cpu, rt) = (ctx.hx.cpu_mut(), &ctx.runtime);
            vec![
                TensorMap::rand(cpu, rt, &[&x, &vp], &[&vp, &x], 5),
                TensorMap::rand(cpu, rt, &[&vp, &vp, &p], &[&vp, &vp], 6),
            ]
        };
        let (full, unit) = (tensors(false, ctx), tensors(true, ctx));
        workload!(
            ctx,
            config,
            "peps",
            "fz2u1",
            chi,
            peps_network(),
            [0, 1, 1],
            full,
            unit
        );
    }
}
