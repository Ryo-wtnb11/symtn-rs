//! Whether the Host and CUDA parts of one operation on a `Mixed` tensor
//! overlap.
//!
//! Each op family that runs on `Mixed` is timed on the same tensor as
//! all-Host (`host`, the narrowed CPU engine), all-GPU (`gpu`) and split
//! (`mixed`: even blocks on the Host, odd blocks on CUDA ordinal 0). Every
//! block of a fixture has the same shape, so the split gives both sides the
//! same work. `host_part` and `gpu_part` time each side's blocks alone, as a
//! tensor on only those coupled sectors; `ideal` is
//! `max(host_part, gpu_part)`, the time a perfect overlap reaches.
//!
//! The fixtures are rank-2 endomorphisms `W ← W`, so a block subset is a
//! tensor on a subset of `W`'s sectors and the part timings are exact.
//!
//! Measurement protocol: `tests/support/bench_protocol.rs` (a row is one op
//! of one fixture; its cells are the modes; each clear drops the structure
//! caches, and the cold call is the `<mode>_cold` row). `--row
//! OP:SYM:STRUCTURE:DTYPE` (as the CSV columns, e.g. `scale:u1:few-large:f64`)
//! or `--row barrier` selects the process's one row. `--min-reps`,
//! `--max-reps` and `--budget-ms` bound one round's window; `--rule-order
//! reverse` (validation only) reverses the modes of a row. Fixture
//! construction and placement stay outside every timed region.
//!
//! No public API synchronizes a CUDA engine, so each `gpu`, `gpu_part` and
//! `mixed` call is followed inside the timed region by a completion barrier,
//! `norm` of a one-element tensor on the same engine (stream-ordered after
//! the op, and downloading); its own cost is the `barrier` row.
//!
//! Timings are evidence, never a CI gate. Run through
//! `scripts/bench-hetero-overlap.sh`. Without the `cuda` feature only the
//! Host rows run.

#[path = "../../tests/support/bench_protocol.rs"]
mod bench_protocol;
#[path = "../../tests/support/su2.rs"]
mod su2;
#[cfg(feature = "cuda")]
use symtn::sector::charge;
use symtn_core as sector_types;

#[cfg(feature = "cuda")]
use std::hint::black_box;
use std::{sync::Arc, time::Duration};

use bench_protocol::{
    diagnostics, run_row, timed, Call, Cell, Hooks, Limits, RuleOrder, Stats, ROUNDS,
};

use su2::{su2_irrep, su2_rule};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{
    Complex64, CpuEngine, Direction, GradedSpace, HermitianTol, Pool, Runtime, TensorMap,
};
#[cfg(feature = "cuda")]
use symtn::{
    expert::Device,
    typed::{BlockShape, CudaDeviceId, CudaEngine, CudaStorage, HeteroEngine},
};

struct Config {
    threads: usize,
    /// `(blocks, degeneracy)` per structure.
    few_large: (usize, usize),
    many_small: (usize, usize),
    /// `OP:SYM:STRUCTURE:DTYPE`, or `barrier`.
    row: String,
    limits: Limits,
    rule_order: RuleOrder,
}

fn parse_shape(raw: &str) -> (usize, usize) {
    let (blocks, deg) = raw.split_once('x').expect("shape is BLOCKSxDEG");
    (blocks.parse().unwrap(), deg.parse().unwrap())
}

fn parse_config() -> Config {
    let mut config = Config {
        threads: 1,
        few_large: (4, 512),
        many_small: (128, 32),
        row: String::new(),
        limits: Limits {
            min_reps: 3,
            max_reps: 30,
            budget: Duration::from_millis(500) / ROUNDS as u32,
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
            "--few-large" => config.few_large = parse_shape(&value),
            "--many-small" => config.many_small = parse_shape(&value),
            "--min-reps" => config.limits.min_reps = value.parse().unwrap(),
            "--max-reps" => config.limits.max_reps = value.parse().unwrap(),
            "--budget-ms" => config.limits.budget = Duration::from_millis(value.parse().unwrap()),
            "--rule-order" => config.rule_order = RuleOrder::parse(&value),
            "--row" => config.row = value,
            _ => panic!("unknown flag {flag}"),
        }
    }
    assert!(!config.row.is_empty(), "--row is required");
    let limits = &config.limits;
    assert!(limits.min_reps >= 1 && limits.max_reps >= limits.min_reps);
    let cpus = bench_protocol::affinity_cpus();
    assert!(
        config.threads <= cpus,
        "--threads {} exceeds the {cpus} CPUs of the affinity mask",
        config.threads
    );
    config
}

/// The engines: the narrowed CPU engine and, with `cuda`, the CUDA engine of
/// ordinal 0 inside one `HeteroEngine`.
struct Ctx {
    #[cfg(feature = "cuda")]
    hx: HeteroEngine,
    #[cfg(feature = "cuda")]
    tiny: TensorMap<U1FusionRule, f64, CudaStorage<f64>>,
    #[cfg(not(feature = "cuda"))]
    cpu: CpuEngine,
}

impl Ctx {
    fn new(threads: usize) -> Self {
        let cpu = if threads == 1 {
            CpuEngine::serial()
        } else {
            CpuEngine::new(Pool::builder().threads(threads).build().unwrap())
        };
        #[cfg(feature = "cuda")]
        {
            let cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
            let mut hx = HeteroEngine::new(cpu, [cuda]).unwrap();
            let leg = GradedSpace::new(U1FusionRule, [(charge(0), 1)]).unwrap();
            let tiny = TensorMap::<U1FusionRule, f64>::rand_with_seed(
                hx.cpu_mut(),
                &Runtime::new(),
                [&leg],
                [&leg],
                1,
            )
            .unwrap()
            .place(hx.cuda_mut(0).unwrap())
            .unwrap();
            Self { hx, tiny }
        }
        #[cfg(not(feature = "cuda"))]
        Self { cpu }
    }

    fn cpu(&mut self) -> &mut CpuEngine {
        #[cfg(feature = "cuda")]
        return self.hx.cpu_mut();
        #[cfg(not(feature = "cuda"))]
        return &mut self.cpu;
    }

    #[cfg(feature = "cuda")]
    fn cuda(&mut self) -> &mut CudaEngine {
        self.hx.cuda_mut(0).unwrap()
    }

    #[cfg(feature = "cuda")]
    fn barrier(&mut self) {
        let cuda = self.hx.cuda_mut(0).unwrap();
        black_box(self.tiny.norm(cuda, 2.0).unwrap());
    }
}

#[cfg(feature = "cuda")]
fn parity(block: BlockShape) -> Device {
    if block.index % 2 == 1 {
        Device::Cuda(0)
    } else {
        Device::Host
    }
}

/// One fixture in every mode's storage (`()` for the CUDA modes without
/// `cuda`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct Set<H, G, M> {
    host: H,
    host_part: H,
    gpu: G,
    gpu_part: G,
    mixed: M,
}

#[derive(Clone, Copy)]
struct Row {
    op: &'static str,
    sym: &'static str,
    structure: &'static str,
    dtype: &'static str,
    threads: usize,
}

/// The diagnostic fields of a row that has no window of its own.
const NO_DIAGNOSTICS: &str = ",,,,,";

impl Row {
    fn label(&self) -> String {
        let Row {
            op,
            sym,
            structure,
            dtype,
            ..
        } = self;
        format!("{op}:{sym}:{structure}:{dtype}")
    }

    fn emit(&self, mode: &str, stats: &Stats, diagnostics: &str) {
        let Row {
            op,
            sym,
            structure,
            dtype,
            threads,
        } = self;
        println!(
            "{op},{sym},{structure},{dtype},{mode},{threads},{:.1},{:.1},{},{:.1},{:.1}{diagnostics}",
            stats.median_us, stats.min_us, stats.reps, stats.round_lo_us, stats.round_hi_us
        );
    }

    /// Emits the cold call and the warm statistics of `mode`.
    fn emit_measured(&self, mode: &str, cell: &Cell) {
        let cold_us = cell.cold_us[0];
        let cold = Stats {
            median_us: cold_us,
            min_us: cold_us,
            reps: 1,
            round_lo_us: cold_us,
            round_hi_us: cold_us,
            rounds_us: Vec::new(),
        };
        self.emit(&format!("{mode}_cold"), &cold, NO_DIAGNOSTICS);
        let warm = &cell.columns[0];
        self.emit(mode, warm, &diagnostics(warm, cell));
    }
}

/// Each clear drops the structure caches (no plan cache is in play); no
/// transfer counters.
const HOOKS: Hooks<Ctx> = Hooks {
    clear: |_| symtn::cache::clear(),
    window_start: || {},
    window_end: || [0, 0],
};

/// `$body` with `$t` the fixture of `$mode` in `$set` and `$e` its engine.
macro_rules! on {
    ($ctx:ident, $set:ident, host, |$t:ident, $e:ident| $body:expr) => {{
        let ($t, $e) = (&$set.host, $ctx.cpu());
        $body
    }};
    ($ctx:ident, $set:ident, host_part, |$t:ident, $e:ident| $body:expr) => {{
        let ($t, $e) = (&$set.host_part, $ctx.cpu());
        $body
    }};
    ($ctx:ident, $set:ident, gpu, |$t:ident, $e:ident| $body:expr) => {{
        let ($t, $e) = (&$set.gpu, $ctx.cuda());
        $body
    }};
    ($ctx:ident, $set:ident, gpu_part, |$t:ident, $e:ident| $body:expr) => {{
        let ($t, $e) = (&$set.gpu_part, $ctx.cuda());
        $body
    }};
    ($ctx:ident, $set:ident, mixed, |$t:ident, $e:ident| $body:expr) => {{
        let ($t, $e) = (&$set.mixed, &mut $ctx.hx);
        $body
    }};
}

/// `$set` with `$body` applied to each mode's fixture on its engine.
macro_rules! map_set {
    ($ctx:ident, $set:ident, |$t:ident, $e:ident| $body:expr) => {{
        let ctx = &mut *$ctx;
        #[cfg(feature = "cuda")]
        let mapped = Set {
            host: on!(ctx, $set, host, |$t, $e| $body),
            host_part: on!(ctx, $set, host_part, |$t, $e| $body),
            gpu: on!(ctx, $set, gpu, |$t, $e| $body),
            gpu_part: on!(ctx, $set, gpu_part, |$t, $e| $body),
            mixed: on!(ctx, $set, mixed, |$t, $e| $body),
        };
        #[cfg(not(feature = "cuda"))]
        let mapped = Set {
            host: on!(ctx, $set, host, |$t, $e| $body),
            host_part: on!(ctx, $set, host_part, |$t, $e| $body),
            gpu: (),
            gpu_part: (),
            mixed: (),
        };
        mapped
    }};
}

/// Every mode's rows of one op.
macro_rules! op_rows {
    ($ctx:ident, $config:ident, $row:expr, $op:literal, $set:ident, |$t:ident, $e:ident| $body:expr) => {{
        let row = Row { op: $op, ..$row };
        if row.label() == $config.row {
            let mut cells: Vec<Call<'_, Ctx>> = vec![
                Box::new(|c, out| {
                    out.push(timed(c, |c| on!(c, $set, host, |$t, $e| $body), |_| {}))
                }),
                Box::new(|c, out| {
                    out.push(timed(
                        c,
                        |c| on!(c, $set, host_part, |$t, $e| $body),
                        |_| {},
                    ))
                }),
            ];
            #[cfg(feature = "cuda")]
            cells.extend([
                Box::new(|c: &mut Ctx, out: &mut Vec<f64>| {
                    out.push(timed(
                        c,
                        |c| on!(c, $set, gpu, |$t, $e| $body),
                        Ctx::barrier,
                    ))
                }) as Call<'_, Ctx>,
                Box::new(|c, out| {
                    out.push(timed(
                        c,
                        |c| on!(c, $set, gpu_part, |$t, $e| $body),
                        Ctx::barrier,
                    ))
                }),
                Box::new(|c, out| {
                    out.push(timed(
                        c,
                        |c| on!(c, $set, mixed, |$t, $e| $body),
                        Ctx::barrier,
                    ))
                }),
            ]);
            let measured = run_row(
                $ctx,
                &$config.limits,
                &HOOKS,
                $config.rule_order,
                &mut cells,
            );
            drop(cells);
            row.emit_measured("host", &measured[0]);
            row.emit_measured("host_part", &measured[1]);
            #[cfg(feature = "cuda")]
            {
                row.emit_measured("gpu", &measured[2]);
                row.emit_measured("gpu_part", &measured[3]);
                let (host_part, gpu_part) = (&measured[1].columns[0], &measured[3].columns[0]);
                row.emit(
                    "ideal",
                    &Stats {
                        median_us: host_part.median_us.max(gpu_part.median_us),
                        min_us: host_part.min_us.max(gpu_part.min_us),
                        reps: host_part.reps.min(gpu_part.reps),
                        round_lo_us: host_part.round_lo_us.max(gpu_part.round_lo_us),
                        round_hi_us: host_part.round_hi_us.max(gpu_part.round_hi_us),
                        rounds_us: Vec::new(),
                    },
                    NO_DIAGNOSTICS,
                );
                row.emit_measured("mixed", &measured[4]);
            }
        }
    }};
}

/// `a + a†`, Hermitian for `eigh_full`.
macro_rules! hermitian {
    ($cpu:expr, $a:expr, $scalar:ty) => {{
        let (cpu, a) = ($cpu, $a);
        let adjoint = a.adjoint(cpu).unwrap().materialize(cpu).unwrap();
        let one = <$scalar>::from(1.0);
        a.axpby(cpu, one, &adjoint, one).unwrap()
    }};
}

/// Every op of one `(sym, structure, dtype)` fixture.
macro_rules! case {
    ($ctx:ident, $config:ident, $sym:literal, $rule:expr, $sector:expr, $structure:expr, $shape:expr, $scalar:ty, $dtype:literal) => {{
        let suffix = format!(":{}:{}:{}", $sym, $structure, $dtype);
        if $config.row.ends_with(&suffix) {
            let (blocks, deg) = $shape;
            let runtime = Runtime::new();
            let rule = Arc::new($rule);
            let all: Vec<_> = (0..blocks).map($sector).collect();
            let space = |sectors: &[_]| {
                GradedSpace::new(
                    Arc::clone(&rule),
                    sectors.iter().map(|sector| (Clone::clone(sector), deg)),
                )
                .unwrap()
            };
            let tensor = |cpu: &mut CpuEngine, sectors: &[_], seed| {
                let w = space(sectors);
                TensorMap::<_, $scalar>::rand_with_seed(cpu, &runtime, [&w], [&w], seed).unwrap()
            };
            let cpu = $ctx.cpu();
            let full = tensor(cpu, &all, 7);
            // The split by block index, in the block order placement sees.
            let order: Vec<_> = full.blocks().unwrap().map(|(sector, _)| sector).collect();
            let host_sectors: Vec<_> = order.iter().step_by(2).cloned().collect();
            let gpu_sectors: Vec<_> = order.iter().skip(1).step_by(2).cloned().collect();
            let host_part = tensor(cpu, &host_sectors, 8);
            let gpu_part = tensor(cpu, &gpu_sectors, 9);
            let full_h = hermitian!(&mut *cpu, &full, $scalar);
            let host_part_h = hermitian!(&mut *cpu, &host_part, $scalar);
            let gpu_part_h = hermitian!(&mut *cpu, &gpu_part, $scalar);

            let plain = make_set!($ctx, full, host_part, gpu_part);
            let herm = make_set!($ctx, full_h, host_part_h, gpu_part_h);
            let adjoint = map_set!($ctx, plain, |t, e| t.adjoint(e).unwrap());

            let row = Row {
                op: "",
                sym: $sym,
                structure: $structure,
                dtype: $dtype,
                threads: $config.threads,
            };
            let (alpha, beta) = (<$scalar>::from(1.5), <$scalar>::from(-0.5));
            op_rows!($ctx, $config, row, "scale", plain, |t, e| t
                .scale(e, alpha)
                .unwrap());
            op_rows!($ctx, $config, row, "axpby", plain, |t, e| t
                .axpby(e, alpha, t, beta)
                .unwrap());
            op_rows!($ctx, $config, row, "inner", plain, |t, e| t
                .inner(e, t)
                .unwrap());
            op_rows!($ctx, $config, row, "twist", plain, |t, e| t
                .twist(e, &[0], Direction::Forward)
                .unwrap());
            op_rows!($ctx, $config, row, "materialize", adjoint, |t, e| t
                .materialize(e)
                .unwrap());
            op_rows!($ctx, $config, row, "qr_compact", plain, |t, e| t
                .qr_compact(e, &[0], &[1])
                .unwrap());
            op_rows!($ctx, $config, row, "svd_compact", plain, |t, e| t
                .svd_compact(e, &[0], &[1])
                .unwrap());
            op_rows!($ctx, $config, row, "eigh_full", herm, |t, e| t
                .eigh_full(e, &[0], &[1], HermitianTol::DEFAULT)
                .unwrap());
        }
    }};
}

/// One Host fixture and its two block subsets in every mode's storage.
macro_rules! make_set {
    ($ctx:ident, $full:expr, $host_part:expr, $gpu_part:expr) => {{
        let (full, host_part, gpu_part) = ($full, $host_part, $gpu_part);
        #[cfg(feature = "cuda")]
        let set = Set {
            gpu: full.place($ctx.cuda()).unwrap(),
            gpu_part: gpu_part.place($ctx.cuda()).unwrap(),
            mixed: full.place(&mut $ctx.hx.by(parity)).unwrap(),
            host: full,
            host_part,
        };
        #[cfg(not(feature = "cuda"))]
        let set = {
            let _ = gpu_part;
            Set {
                host: full,
                host_part,
                gpu: (),
                gpu_part: (),
                mixed: (),
            }
        };
        set
    }};
}

fn main() {
    let config = &parse_config();
    let ctx = &mut Ctx::new(config.threads);
    bench_protocol::prime(ctx.cpu());
    #[cfg(feature = "cuda")]
    ctx.barrier();
    let movement = bench_protocol::movement(ctx.cpu());
    println!(
        "{}",
        bench_protocol::header(
            config.rule_order,
            movement,
            bench_protocol::affinity_cpus(),
            &config.row,
        )
    );
    println!(
        "# hetero_overlap: cpu_threads={} provider=cpu-faer cuda={} build={} \
         few-large={}x{} many-small={}x{} min_reps={} max_reps={} budget_ms={}",
        config.threads,
        cfg!(feature = "cuda"),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        config.few_large.0,
        config.few_large.1,
        config.many_small.0,
        config.many_small.1,
        config.limits.min_reps,
        config.limits.max_reps,
        config.limits.budget.as_millis(),
    );
    println!("# split: even block index on Host, odd on CUDA ordinal 0; ideal = max(host_part, gpu_part)");
    println!(
        "op,sym,structure,dtype,mode,threads,median_us,min_us,reps,round_lo_us,round_hi_us,{}",
        bench_protocol::DIAGNOSTICS
    );
    #[cfg(feature = "cuda")]
    if config.row == "barrier" {
        let mut cells: Vec<Call<'_, Ctx>> =
            vec![Box::new(|c, out| out.push(timed(c, Ctx::barrier, |_| {})))];
        let measured = run_row(ctx, &config.limits, &HOOKS, config.rule_order, &mut cells);
        Row {
            op: "barrier",
            sym: "u1",
            structure: "one-element",
            dtype: "f64",
            threads: config.threads,
        }
        .emit_measured("gpu", &measured[0]);
    }
    for (structure, shape) in [
        ("few-large", config.few_large),
        ("many-small", config.many_small),
    ] {
        let u1 = |q: usize| U1Irrep::new(q as i32).unwrap();
        case!(
            ctx,
            config,
            "u1",
            U1FusionRule,
            u1,
            structure,
            shape,
            f64,
            "f64"
        );
        case!(
            ctx,
            config,
            "u1",
            U1FusionRule,
            u1,
            structure,
            shape,
            Complex64,
            "c64"
        );
        case!(
            ctx,
            config,
            "su2",
            su2_rule(),
            su2_irrep,
            structure,
            shape,
            f64,
            "f64"
        );
        case!(
            ctx,
            config,
            "su2",
            su2_rule(),
            su2_irrep,
            structure,
            shape,
            Complex64,
            "c64"
        );
    }
    assert!(
        bench_protocol::row_ran(),
        "--row {} matches no row",
        config.row
    );
}
