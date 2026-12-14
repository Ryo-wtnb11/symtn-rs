//! Whether the Host and CUDA parts of one operation on a `Mixed` tensor
//! overlap (hetero-engine design §11, L2b).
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
//! Protocol per row: clear the structure caches, time one cold call
//! (`<mode>_cold`), run one warm-up, then time warm calls until `--min-reps`
//! and either `--max-reps` or `--budget-ms` is reached. Fixture construction
//! and placement stay outside every timed region. Engines live for the whole
//! process, so their own scratch stays warm after the first row.
//!
//! No public API synchronizes a CUDA engine, so each `gpu`, `gpu_part` and
//! `mixed` call is followed inside the timed region by a completion barrier,
//! `norm` of a one-element tensor on the same engine (stream-ordered after
//! the op, and downloading); its own cost is the `barrier` row.
//!
//! Timings are evidence, never a CI gate. Run through
//! `scripts/bench-hetero-overlap.sh`. Without the `cuda` feature only the
//! Host rows run.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;

use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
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
    min_reps: usize,
    max_reps: usize,
    budget: Duration,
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
        min_reps: 3,
        max_reps: 30,
        budget: Duration::from_millis(500),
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
            "--min-reps" => config.min_reps = value.parse().unwrap(),
            "--max-reps" => config.max_reps = value.parse().unwrap(),
            "--budget-ms" => config.budget = Duration::from_millis(value.parse().unwrap()),
            _ => panic!("unknown flag {flag}"),
        }
    }
    assert!(config.min_reps >= 1 && config.max_reps >= config.min_reps);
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
            let leg = GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 1)])
                .unwrap();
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

struct Stats {
    median_us: f64,
    min_us: f64,
    reps: usize,
}

#[derive(Clone, Copy)]
struct Row {
    op: &'static str,
    sym: &'static str,
    structure: &'static str,
    dtype: &'static str,
    threads: usize,
}

impl Row {
    fn emit(&self, mode: &str, stats: &Stats) {
        let Row {
            op,
            sym,
            structure,
            dtype,
            threads,
        } = self;
        println!(
            "{op},{sym},{structure},{dtype},{mode},{threads},{:.1},{:.1},{}",
            stats.median_us, stats.min_us, stats.reps
        );
    }

    /// Emits the cold call and the warm statistics of `mode`; returns the
    /// warm ones.
    fn emit_measured(&self, mode: &str, (cold_us, warm): (f64, Stats)) -> Stats {
        let cold = Stats {
            median_us: cold_us,
            min_us: cold_us,
            reps: 1,
        };
        self.emit(&format!("{mode}_cold"), &cold);
        self.emit(mode, &warm);
        warm
    }
}

fn measure<T>(ctx: &mut Ctx, config: &Config, mut call: impl FnMut(&mut Ctx) -> T) -> (f64, Stats) {
    let micros = |elapsed: Duration| elapsed.as_secs_f64() * 1e6;
    symtn::cache::clear();
    let start = Instant::now();
    let output = call(ctx);
    let cold = micros(start.elapsed());
    drop(black_box(output));
    drop(black_box(call(ctx)));
    let mut samples = Vec::with_capacity(config.max_reps);
    let window = Instant::now();
    while samples.len() < config.min_reps
        || (samples.len() < config.max_reps && window.elapsed() < config.budget)
    {
        let start = Instant::now();
        let output = call(ctx);
        samples.push(micros(start.elapsed()));
        drop(black_box(output));
    }
    samples.sort_by(f64::total_cmp);
    let stats = Stats {
        median_us: samples[samples.len() / 2],
        min_us: samples[0],
        reps: samples.len(),
    };
    (cold, stats)
}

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
        let host_part = {
            row.emit_measured(
                "host",
                measure($ctx, $config, |c| on!(c, $set, host, |$t, $e| $body)),
            );
            row.emit_measured(
                "host_part",
                measure($ctx, $config, |c| on!(c, $set, host_part, |$t, $e| $body)),
            )
        };
        #[cfg(feature = "cuda")]
        {
            row.emit_measured(
                "gpu",
                measure($ctx, $config, |c| {
                    let output = on!(c, $set, gpu, |$t, $e| $body);
                    c.barrier();
                    output
                }),
            );
            let gpu_part = row.emit_measured(
                "gpu_part",
                measure($ctx, $config, |c| {
                    let output = on!(c, $set, gpu_part, |$t, $e| $body);
                    c.barrier();
                    output
                }),
            );
            row.emit(
                "ideal",
                &Stats {
                    median_us: host_part.median_us.max(gpu_part.median_us),
                    min_us: host_part.min_us.max(gpu_part.min_us),
                    reps: host_part.reps.min(gpu_part.reps),
                },
            );
            row.emit_measured(
                "mixed",
                measure($ctx, $config, |c| {
                    let output = on!(c, $set, mixed, |$t, $e| $body);
                    c.barrier();
                    output
                }),
            );
        }
        #[cfg(not(feature = "cuda"))]
        let _ = host_part;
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
        let (blocks, deg) = $shape;
        let runtime = Runtime::new();
        let rule = Arc::new($rule);
        let all: Vec<_> = (0..blocks).map($sector).collect();
        let space = |sectors: &[_]| {
            GradedSpace::try_new(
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
        config.min_reps,
        config.max_reps,
        config.budget.as_millis(),
    );
    println!("# split: even block index on Host, odd on CUDA ordinal 0; ideal = max(host_part, gpu_part)");
    println!("op,sym,structure,dtype,mode,threads,median_us,min_us,reps");
    #[cfg(feature = "cuda")]
    {
        let (cold, warm) = measure(ctx, config, Ctx::barrier);
        Row {
            op: "barrier",
            sym: "u1",
            structure: "one-element",
            dtype: "f64",
            threads: config.threads,
        }
        .emit_measured("gpu", (cold, warm));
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
}
