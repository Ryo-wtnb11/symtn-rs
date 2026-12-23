//! Revision-pinned device performance baseline for the existing CUDA path.
//!
//! Mirrors the Host protocol of `symtn/benches/operation_matrix.rs`: a fresh
//! `Runtime` per row, the fixture built before the timer, one cold call then a
//! warm-up then `--iterations` measured calls, correctness checked after the
//! timer, environment header lines, a CSV table, and caller-thread allocation
//! counters. It adds the device columns: host/device
//! transfer calls and bytes, device buffer allocations, GEMM submissions and
//! cuSOLVER calls, read from `symtn::expert::cuda_transfer_stats`.
//!
//! This is a validation fixture. It never gates CI on wall clock, and no
//! measured value feeds a dispatch decision.
//!
//! Run through `benchmarks/cuda_operation_matrix.sh`.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;
#[path = "../../tests/support/counting_alloc.rs"]
mod counting_alloc;

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "cuda_operation_matrix measures the CUDA device path and is unsupported without the \
         `cuda` feature; rebuild with `--no-default-features --features cuda,cpu-faer`"
    );
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
fn main() {
    device::run();
}

#[cfg(feature = "cuda")]
mod device {
    use super::counting_alloc;
    use super::su2::{su2_irrep, su2_rule};
    use std::{hint::black_box, time::Instant};
    use symtn::sector::charge;

    use symtn::expert::{cuda_transfer_stats, CudaTransferStats};
    use symtn::sector::{
        CheckedFusionAlgebra, MultiplicityFreeAdmissionMode, MultiplicityFreeRigidSymbols,
        SectorCodec, TypedSectorAdmission,
    };
    use symtn::sector::{
        FermionParityFusionRule, FermionParityIrrep, ProductSector, U1FusionRule, U1Irrep,
    };
    use symtn::typed::FusionAlgebraError;
    use symtn::typed::{Complex32, Complex64};
    use symtn::typed::{
        ContractSpec, CpuEngine, CudaDeviceId, CudaEngine, CudaStorage, Eigh, FactorScalar,
        GradedSpace, Qr, Runtime, SpectrumMagnitude, Svd, TensorMap, Truncation,
    };
    use symtn_network::Network;

    /// Fixture families. The parameters are explicit CLI inputs; nothing in
    /// symtn or in this harness dispatches on them.
    const FAMILIES: [&str; 2] = ["many-small", "few-large"];

    pub(super) struct Config {
        /// Coupled block count per family, in `FAMILIES` order.
        pub blocks: [usize; 2],
        /// Per-sector degeneracy per family, in `FAMILIES` order.
        pub degeneracy: [usize; 2],
        pub iterations: usize,
        pub warmup: usize,
        pub device: usize,
        pub precision: Precision,
    }

    /// Which payload lanes one invocation emits.
    ///
    /// Not "all four by default", and the reason is a resource limit rather
    /// than a preference: the protocol builds a **fresh `Runtime` per row**,
    /// and each one creates a CUDA context and a cuTENSOR handle. Emitting all
    /// four lanes in one process roughly triples the row count and the run
    /// dies before the last provider with `cutensorCreate returned status 14`
    /// (observed on an A100, CUDA 12.6, cuTENSOR 2.5.0; see
    /// `benchmarks/history/cuda-typed-single-precision-factorizations-2026-09-21.md`).
    /// Splitting the lanes across invocations keeps each process inside the
    /// limit and leaves the pinned double-precision baseline exactly the rows
    /// and order it always had.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum Precision {
        Double,
        Single,
        All,
    }

    impl Precision {
        fn double(self) -> bool {
            matches!(self, Self::Double | Self::All)
        }

        fn single(self) -> bool {
            matches!(self, Self::Single | Self::All)
        }
    }

    fn parse_pair(name: &str, raw: &str) -> [usize; 2] {
        let mut parts = raw.split(',');
        let first = parts.next().unwrap_or_default();
        let second = parts.next().unwrap_or(first);
        if parts.next().is_some() {
            panic!("{name} takes at most two comma-separated values (many-small,few-large)");
        }
        [
            first
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} many-small value must be an integer")),
            second
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} few-large value must be an integer")),
        ]
    }

    fn parse_config() -> Config {
        let mut config = Config {
            blocks: [64, 4],
            degeneracy: [4, 64],
            iterations: 20,
            warmup: 3,
            device: 0,
            precision: Precision::Double,
        };
        let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .unwrap_or_else(|| panic!("{flag} requires a value"));
            match flag.as_str() {
                "--blocks" => config.blocks = parse_pair("--blocks", &value),
                "--degeneracy" => config.degeneracy = parse_pair("--degeneracy", &value),
                "--iterations" => {
                    config.iterations = value.parse().expect("--iterations must be an integer")
                }
                "--warmup" => config.warmup = value.parse().expect("--warmup must be an integer"),
                "--device" => config.device = value.parse().expect("--device must be an integer"),
                "--precision" => {
                    config.precision = match value.as_str() {
                        "double" => Precision::Double,
                        "single" => Precision::Single,
                        "all" => Precision::All,
                        other => {
                            panic!("--precision takes `double`, `single` or `all`, not `{other}`")
                        }
                    }
                }
                other => panic!(
                    "unknown flag `{other}`; supported: --blocks, --degeneracy, --iterations, \
                     --warmup, --device, --precision"
                ),
            }
        }
        assert!(config.iterations > 0, "--iterations must be positive");
        config
    }

    /// Payload dtypes this baseline covers: all four device payloads, which
    /// differ in element size and in whether they carry an imaginary part.
    ///
    /// The bound stays `CudaFactorizationPayload` because the matrix runs
    /// device factorizations. The marker admits `f32`/`Complex32` as well,
    /// so single-precision rows need no split into a base half and a
    /// factorization half; the rows are an instantiation and the harness
    /// stays one piece. Device QR keeps its own row set (below).
    ///
    /// `CHECK_TOLERANCE` is the correctness verdict's bound, not a measured
    /// quantity. It is stated per real lane rather than shared, so a
    /// single-precision row is not judged against a double-precision epsilon.
    /// The double-precision values are unchanged, so the pinned baseline CSVs
    /// keep their `check` column bit for bit.
    pub(super) trait HarnessScalar:
        symtn::typed::CudaFactorizationPayload + SpectrumMagnitude
    {
        const NAME: &'static str;
        const CHECK_TOLERANCE: f64;
        fn entry(real: f64, imaginary: f64) -> Self;
        fn distance(self, other: Self) -> f64;
        /// The real spectrum factor in the payload dtype its vectors carry.
        fn from_spectrum<R>(
            cuda: &mut CudaEngine,
            s: TensorMap<
                R,
                <Self as FactorScalar>::Real,
                CudaStorage<<Self as FactorScalar>::Real>,
            >,
        ) -> TensorMap<R, Self, CudaStorage<Self>>
        where
            R: TypedSectorAdmission<
                    Error = FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols<Scalar = f64>
                + CheckedFusionAlgebra
                + SectorCodec;
    }

    /// The double-precision verdict bound, unchanged from the revision the
    /// baseline CSVs were pinned at.
    const DOUBLE_CHECK_TOLERANCE: f64 = 1.0e-9;

    impl HarnessScalar for f64 {
        const NAME: &'static str = "f64";
        const CHECK_TOLERANCE: f64 = DOUBLE_CHECK_TOLERANCE;
        fn entry(real: f64, _imaginary: f64) -> Self {
            real
        }
        fn distance(self, other: Self) -> f64 {
            (self - other).abs()
        }
        fn from_spectrum<R>(
            _: &mut CudaEngine,
            s: TensorMap<R, f64, CudaStorage<f64>>,
        ) -> TensorMap<R, Self, CudaStorage<Self>>
        where
            R: TypedSectorAdmission<
                    Error = FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols<Scalar = f64>
                + CheckedFusionAlgebra
                + SectorCodec,
        {
            s
        }
    }

    impl HarnessScalar for Complex64 {
        const NAME: &'static str = "c64";
        const CHECK_TOLERANCE: f64 = DOUBLE_CHECK_TOLERANCE;
        fn entry(real: f64, imaginary: f64) -> Self {
            Complex64::new(real, imaginary)
        }
        fn distance(self, other: Self) -> f64 {
            (self - other).norm()
        }
        fn from_spectrum<R>(
            cuda: &mut CudaEngine,
            s: TensorMap<R, f64, CudaStorage<f64>>,
        ) -> TensorMap<R, Self, CudaStorage<Self>>
        where
            R: TypedSectorAdmission<
                    Error = FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols<Scalar = f64>
                + CheckedFusionAlgebra
                + SectorCodec,
        {
            s.convert::<Complex64>(cuda).expect("device convert")
        }
    }

    /// The verdict threshold on the single-precision lane, `2^15` times the
    /// double one (about `3.3e-5`, roughly `275 * eps(f32)`). It is an
    /// **empirical** verdict threshold, checked against the A100 smoke run
    /// (zero `not-ok` rows), not derived from an error bound. The tests derive their bounds as
    /// `K * sqrt(n) * kappa * eps(real(D))` instead.
    const SINGLE_CHECK_TOLERANCE: f64 = DOUBLE_CHECK_TOLERANCE * 32768.0;

    impl HarnessScalar for f32 {
        const NAME: &'static str = "f32";
        const CHECK_TOLERANCE: f64 = SINGLE_CHECK_TOLERANCE;
        fn entry(real: f64, _imaginary: f64) -> Self {
            real as f32
        }
        fn distance(self, other: Self) -> f64 {
            f64::from((self - other).abs())
        }
        fn from_spectrum<R>(
            _: &mut CudaEngine,
            s: TensorMap<R, f32, CudaStorage<f32>>,
        ) -> TensorMap<R, Self, CudaStorage<Self>>
        where
            R: TypedSectorAdmission<
                    Error = FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols<Scalar = f64>
                + CheckedFusionAlgebra
                + SectorCodec,
        {
            s
        }
    }

    impl HarnessScalar for Complex32 {
        const NAME: &'static str = "c32";
        const CHECK_TOLERANCE: f64 = SINGLE_CHECK_TOLERANCE;
        fn entry(real: f64, imaginary: f64) -> Self {
            Complex32::new(real as f32, imaginary as f32)
        }
        fn distance(self, other: Self) -> f64 {
            f64::from((self - other).norm())
        }
        fn from_spectrum<R>(
            cuda: &mut CudaEngine,
            s: TensorMap<R, f32, CudaStorage<f32>>,
        ) -> TensorMap<R, Self, CudaStorage<Self>>
        where
            R: TypedSectorAdmission<
                    Error = FusionAlgebraError,
                    Mode = MultiplicityFreeAdmissionMode,
                > + MultiplicityFreeRigidSymbols<Scalar = f64>
                + CheckedFusionAlgebra
                + SectorCodec,
        {
            s.convert::<Complex32>(cuda).expect("device convert")
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Sample {
        nanos: u64,
        alloc_calls: u64,
        alloc_bytes: u64,
        device: CudaTransferStats,
        barrier_d2h_calls: u64,
        barrier_d2h_bytes: u64,
    }

    fn stats_delta(after: CudaTransferStats, before: CudaTransferStats) -> CudaTransferStats {
        CudaTransferStats {
            h2d_calls: after.h2d_calls - before.h2d_calls,
            h2d_bytes: after.h2d_bytes - before.h2d_bytes,
            d2h_calls: after.d2h_calls - before.d2h_calls,
            d2h_bytes: after.d2h_bytes - before.d2h_bytes,
            device_allocs: after.device_allocs - before.device_allocs,
            gemm_calls: after.gemm_calls - before.gemm_calls,
            solver_calls: after.solver_calls - before.solver_calls,
            copy_calls: after.copy_calls - before.copy_calls,
            elementwise_calls: after.elementwise_calls - before.elementwise_calls,
            gauge_ops: after.gauge_ops - before.gauge_ops,
            move_launches: after.move_launches - before.move_launches,
            grouped_gemm_launches: after.grouped_gemm_launches - before.grouped_gemm_launches,
            small_factor_launches: after.small_factor_launches - before.small_factor_launches,
        }
    }

    /// One measured call. Setup stays outside the timed region and the owned
    /// result is handed back rather than dropped inside it. The clock stops
    /// after the completion barrier, so the elapsed time covers the device
    /// work the call queued; the allocation and phase device columns close
    /// before the barrier, whose downloads go to separate columns.
    fn measure<T, G: ?Sized>(
        engine: &mut G,
        mut operation: impl FnMut(&mut G) -> T,
        mut barrier: impl FnMut(&mut G),
    ) -> (T, Sample) {
        let before = cuda_transfer_stats();
        counting_alloc::start();
        let start = Instant::now();
        let output = operation(engine);
        let allocs = counting_alloc::stop();
        black_box(&output);
        let after = cuda_transfer_stats();
        barrier(engine);
        let nanos = start.elapsed().as_nanos() as u64;
        let after_barrier = cuda_transfer_stats();
        (
            output,
            Sample {
                nanos,
                alloc_calls: allocs.calls,
                alloc_bytes: allocs.bytes,
                device: stats_delta(after, before),
                barrier_d2h_calls: after_barrier.d2h_calls - after.d2h_calls,
                barrier_d2h_bytes: after_barrier.d2h_bytes - after.d2h_bytes,
            },
        )
    }

    fn median(values: &mut [u64]) -> u64 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn summarize(samples: &[Sample]) -> (Sample, u64) {
        let field = |get: fn(&Sample) -> u64| {
            let mut values: Vec<u64> = samples.iter().map(get).collect();
            median(&mut values)
        };
        let minimum = samples.iter().map(|sample| sample.nanos).min().unwrap_or(0);
        (
            Sample {
                nanos: field(|sample| sample.nanos),
                alloc_calls: field(|sample| sample.alloc_calls),
                alloc_bytes: field(|sample| sample.alloc_bytes),
                device: CudaTransferStats {
                    h2d_calls: field(|sample| sample.device.h2d_calls),
                    h2d_bytes: field(|sample| sample.device.h2d_bytes),
                    d2h_calls: field(|sample| sample.device.d2h_calls),
                    d2h_bytes: field(|sample| sample.device.d2h_bytes),
                    device_allocs: field(|sample| sample.device.device_allocs),
                    gemm_calls: field(|sample| sample.device.gemm_calls),
                    solver_calls: field(|sample| sample.device.solver_calls),
                    copy_calls: field(|sample| sample.device.copy_calls),
                    elementwise_calls: field(|sample| sample.device.elementwise_calls),
                    gauge_ops: field(|sample| sample.device.gauge_ops),
                    move_launches: field(|sample| sample.device.move_launches),
                    grouped_gemm_launches: field(|sample| sample.device.grouped_gemm_launches),
                    small_factor_launches: field(|sample| sample.device.small_factor_launches),
                },
                barrier_d2h_calls: field(|sample| sample.barrier_d2h_calls),
                barrier_d2h_bytes: field(|sample| sample.barrier_d2h_bytes),
            },
            minimum,
        )
    }

    #[derive(Clone, Copy)]
    struct Labels<'a> {
        provider: &'a str,
        dtype: &'a str,
        family: &'a str,
        blocks: usize,
        degeneracy: usize,
        operation: &'a str,
    }

    /// One printable phase of a row. Rows are buffered rather than printed as
    /// they are measured, because the `check` column is only known once both
    /// phases have run.
    struct PhaseRow {
        phase: &'static str,
        iterations: usize,
        sample: Sample,
        minimum: u64,
    }

    /// Host arms cannot fail: their `Result` exists only so both arms share one
    /// `bench` signature.
    type Never = std::convert::Infallible;

    #[allow(clippy::too_many_arguments)]
    fn print_row(
        labels: Labels<'_>,
        target: &str,
        phase: &str,
        iterations: usize,
        sample: &Sample,
        minimum: u64,
        check: &str,
    ) {
        println!(
            "{provider},{dtype},{family},{blocks},{degeneracy},{operation},{target},{phase},\
             {iterations},{median},{minimum},{alloc_calls},{alloc_bytes},{h2d_calls},{h2d_bytes},\
             {d2h_calls},{d2h_bytes},{device_allocs},{gemm_calls},{solver_calls},{copy_calls},\
             {barrier_calls},{barrier_bytes},{check}",
            provider = labels.provider,
            dtype = labels.dtype,
            family = labels.family,
            blocks = labels.blocks,
            degeneracy = labels.degeneracy,
            operation = labels.operation,
            median = sample.nanos,
            alloc_calls = sample.alloc_calls,
            alloc_bytes = sample.alloc_bytes,
            h2d_calls = sample.device.h2d_calls,
            h2d_bytes = sample.device.h2d_bytes,
            d2h_calls = sample.device.d2h_calls,
            d2h_bytes = sample.device.d2h_bytes,
            device_allocs = sample.device.device_allocs,
            gemm_calls = sample.device.gemm_calls,
            solver_calls = sample.device.solver_calls,
            copy_calls = sample.device.copy_calls,
            barrier_calls = sample.barrier_d2h_calls,
            barrier_bytes = sample.barrier_d2h_bytes,
        );
    }

    fn print_rows(labels: Labels<'_>, target: &str, rows: &[PhaseRow], check: &str) {
        for row in rows {
            print_row(
                labels,
                target,
                row.phase,
                row.iterations,
                &row.sample,
                row.minimum,
                check,
            );
        }
    }

    fn print_skip(labels: Labels<'_>, target: &str, reason: &str) {
        print_row(
            labels,
            target,
            "skipped",
            0,
            &Sample::default(),
            0,
            &sanitize(reason),
        );
    }

    fn sanitize(text: &str) -> String {
        text.replace([',', '\n', '\r'], "; ")
    }

    /// Runs the first call, the warm-up, and the measured warm iterations of
    /// one operation, and hands back the first call's output together with the
    /// unprinted phase rows. Nothing is validated here: the caller checks the
    /// returned output after both phases have been measured.
    fn bench<T, E: std::fmt::Display, G: ?Sized>(
        config: &Config,
        engine: &mut G,
        first_phase: &'static str,
        mut operation: impl FnMut(&mut G) -> Result<T, E>,
        mut barrier: impl FnMut(&mut G),
    ) -> Result<(T, [PhaseRow; 2]), String> {
        let (first, cold) = measure(engine, &mut operation, &mut barrier);
        let first = first.map_err(|error| sanitize(&error.to_string()))?;
        for _ in 0..config.warmup {
            black_box(operation(engine).map_err(|error| sanitize(&error.to_string()))?);
        }
        let mut samples = Vec::with_capacity(config.iterations);
        for _ in 0..config.iterations {
            let (output, sample) = measure(engine, &mut operation, &mut barrier);
            drop(output.map_err(|error| sanitize(&error.to_string()))?);
            samples.push(sample);
        }
        let (warm, minimum) = summarize(&samples);
        Ok((
            first,
            [
                PhaseRow {
                    phase: first_phase,
                    iterations: 1,
                    sample: cold,
                    minimum: cold.nanos,
                },
                PhaseRow {
                    phase: "warm",
                    iterations: config.iterations,
                    sample: warm,
                    minimum,
                },
            ],
        ))
    }

    fn payload_close<D: HarnessScalar + Copy>(
        actual: &[D],
        expected: &[D],
        tolerance: f64,
    ) -> bool {
        actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(&actual, &expected)| {
                actual.distance(expected) <= tolerance * (1.0 + expected.magnitude())
            })
    }

    fn verdict(ok: bool, name: &str) -> String {
        if ok {
            format!("ok:{name}")
        } else {
            format!("MISMATCH:{name}")
        }
    }

    pub(super) fn run() {
        let config = parse_config();
        print_header(&config);
        run_all(&config);
    }

    fn print_header(config: &Config) {
        println!(
            "# symtn_authority={}",
            std::env::var("SYMTN_AUTHORITY").unwrap_or_else(|_| "unknown".into())
        );
        println!(
            "# tenferro_authority={}",
            std::env::var("TENFERRO_AUTHORITY").unwrap_or_else(|_| "unknown".into())
        );
        println!(
            "# cuda_env TENFERRO_CUTENSOR_PATH={} CUDA_VISIBLE_DEVICES={} device_ordinal={}",
            std::env::var("TENFERRO_CUTENSOR_PATH").unwrap_or_else(|_| "unset".into()),
            std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_else(|_| "unset".into()),
            config.device
        );
        println!(
            "# fixtures families={FAMILIES:?} blocks={:?} degeneracy={:?} rank=2 \
             shape=endomorphism[V;V]",
            config.blocks, config.degeneracy
        );
        println!(
            "# protocol fresh_Runtime_per_row fixture_before_timer first_call warmup={} \
             warm_iterations={} statistic=per_iteration_median(+ns_min) \
             correctness_checked_after_both_timed_phases",
            config.warmup, config.iterations
        );
        println!(
            "# cold_scope=cold is the first call of the measured operation on a fresh Runtime; \
             the fixture's own upload and engine warm-up have already run, so CUDA state and \
             interned space structures may be warm. Rows whose measured operation is itself \
             performed during fixture setup report first_after_setup instead of cold"
        );
        println!(
            "# sampling=one process per invocation; unlike the Host operation_matrix wrapper \
             there is no three-process median, so a row carries this process's per-iteration \
             median only"
        );
        println!(
            "# allocation_scope=caller-thread Rust allocation calls and requested bytes during \
             the timed region; excludes worker threads, frees, and device memory"
        );
        println!(
            "# device_counter_scope=caller-thread symtn_dense::cuda_transfer_stats deltas over the timed \
             region; device_allocs counts uploads plus tenferro tensors wrapped as \
             CudaDenseStorage and excludes tenferro-internal solver workspaces"
        );
        println!(
            "# peak_device_memory=NA: neither symtn nor tenferro exposes a device allocation \
             high-water mark, and a per-row nvidia-smi sample would observe the whole device \
             rather than this process's buffers"
        );
        println!(
            "# synchronization=NA: no device synchronization is reachable through symtn's \
             public API, and a successful tenferro submission does not synchronize, so each \
             timed call ends with a completion barrier inside the timed region: norm() on \
             one fixture input, which launches one block-dot kernel and downloads the \
             per-tile sums, and uploads a block table only on its first call per block \
             structure. ns_median and ns_min include the barrier's own cost; only its \
             downloads are recorded, in the barrier_* columns, and none of its traffic or \
             allocations is included in the phase columns"
        );
        // The tenferro backend library initialization (cuTENSOR,
        // cuSOLVER/cuBLAS handles) is paid by the warm-up each row's fresh
        // engine runs during fixture setup, so it is reported here rather than
        // in the `cold` cells. `first` is this process's first CUDA engine and
        // also pays CUDA context creation; `second` is a second fresh engine in
        // the same process. Both are one observation, not a median.
        let open_and_warm = || {
            let start = Instant::now();
            let mut engine = cuda_engine(config);
            symtn::expert::CudaDenseContext::new(&mut engine)
                .and_then(|mut context| context.warm_up())
                .expect("CUDA engine warm-up for the construction measurement");
            start.elapsed().as_nanos()
        };
        let first_build_ns = open_and_warm();
        let second_build_ns = open_and_warm();
        println!(
            "# engine_open_ns first={first_build_ns} second={second_build_ns} \
             scope=one CudaEngine::open(device) plus CudaDenseContext::warm_up each, one \
             observation, first includes CUDA context creation"
        );
        println!(
            "# tensorkit_cuda_comparison=absent: neither TensorKit nor QSpace has a matched \
             CUDA fixture for these rows at this revision"
        );
        println!(
            "provider,dtype,family,blocks,degeneracy,operation,target,phase,iterations,\
             ns_median,ns_min,alloc_calls,alloc_bytes,h2d_calls,h2d_bytes,d2h_calls,d2h_bytes,\
             device_allocs,gemm_calls,solver_calls,copy_calls,barrier_d2h_calls,\
             barrier_d2h_bytes,check"
        );
    }

    struct Fixture<R, D>
    where
        R: SectorCodec,
        D: HarnessScalar,
    {
        /// Kept so the row's tensors outlive their Runtime borrow; the field
        /// itself is never read.
        #[allow(dead_code)]
        runtime: Runtime,
        host: Vec<TensorMap<R, D>>,
        device: Vec<TensorMap<R, D, CudaStorage<D>>>,
        hermitian_host: Option<TensorMap<R, D>>,
        hermitian_device: Option<TensorMap<R, D, CudaStorage<D>>>,
    }

    /// The CUDA engine every row opens on the configured device.
    fn cuda_engine(config: &Config) -> CudaEngine {
        let ordinal = u32::try_from(config.device).expect("--device fits in u32");
        CudaEngine::open(CudaDeviceId::from_ordinal(ordinal)).expect("CUDA engine")
    }

    /// Builds one row's Runtime, engines (a fresh CUDA engine, warmed up so
    /// backend initialization stays out of the `cold` cells), Host fixture and
    /// device upload. Everything here happens before any timer starts.
    fn fixture<R, D>(
        config: &Config,
        space: &GradedSpace<R>,
        count: usize,
    ) -> (Fixture<R, D>, CpuEngine, CudaEngine)
    where
        R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
            + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec
            + Send
            + Sync
            + 'static,
        D: HarnessScalar,
    {
        let runtime = Runtime::new();
        let mut cpu = CpuEngine::serial();
        let mut cuda = cuda_engine(config);
        symtn::expert::CudaDenseContext::new(&mut cuda)
            .and_then(|mut context| context.warm_up())
            .expect("CUDA engine warm-up");
        let host: Vec<TensorMap<R, D>> = (0..count)
            .map(|index| {
                let shift = index as f64;
                TensorMap::from_subblock_fn(
                    &mut cpu,
                    &runtime,
                    [space],
                    [space],
                    move |_, indices| {
                        let row = indices[0] as f64;
                        let column = indices[1] as f64;
                        D::entry(
                            1.0 + shift + 0.5 * row + 0.25 * column,
                            0.125 * row - 0.0625 * column - 0.03125 * shift,
                        )
                    },
                )
                .expect("Host fixture tensor")
            })
            .collect();
        let device = host
            .iter()
            .map(|tensor| tensor.place(&mut cuda).expect("fixture upload"))
            .collect();
        let hermitian_host = TensorMap::<R, D>::from_subblock_fn(
            &mut cpu,
            &runtime,
            [space],
            [space],
            |_, indices| {
                let (row, column) = (indices[0], indices[1]);
                if row == column {
                    D::entry(row as f64 + 1.0, 0.0)
                } else {
                    let magnitude = 0.25 / (1.0 + row.abs_diff(column) as f64);
                    D::entry(magnitude, if row < column { 0.125 } else { -0.125 })
                }
            },
        )
        .ok();
        let hermitian_device = hermitian_host
            .as_ref()
            .and_then(|tensor| tensor.place(&mut cuda).ok());
        (
            Fixture {
                runtime,
                host,
                device,
                hermitian_host,
                hermitian_device,
            },
            cpu,
            cuda,
        )
    }

    /// Prints both arms of a row whose device probe failed, so an unsupported
    /// boundary stays visible in the table instead of vanishing.
    fn skip_row(labels: Labels<'_>, reason: &str) {
        print_skip(labels, "cuda", reason);
        print_skip(labels, "host", reason);
    }

    fn run_dtype<R, D>(
        config: &Config,
        provider: &str,
        family: &str,
        blocks: usize,
        degeneracy: usize,
        space: &GradedSpace<R>,
    ) where
        R: TypedSectorAdmission<
                Sector = <R as symtn::sector::SectorCodec>::Sector,
                Error = FusionAlgebraError,
                Mode = MultiplicityFreeAdmissionMode,
            > + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec
            + Send
            + Sync
            + 'static,
        D: HarnessScalar,
    {
        let label = |operation: &'static str| Labels {
            provider,
            dtype: D::NAME,
            family,
            blocks,
            degeneracy,
            operation,
        };
        let tolerance = D::CHECK_TOLERANCE;
        let alpha = D::entry(1.5, 0.25);
        let beta = D::entry(-0.5, 0.125);
        let factor = D::entry(2.0, -0.5);

        // transfer roundtrip; the measured operations also run during fixture
        // setup, so their first phase is reported as first_after_setup
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            let source = &fixture.host[0];
            let uploaded = &fixture.device[0];
            let barrier = |engine: &mut _| {
                let _ = uploaded.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "first_after_setup",
                |engine: &mut CudaEngine| source.place(engine),
                barrier,
            ) {
                Err(reason) => skip_row(label("place_cuda"), &reason),
                Ok((first, rows)) => {
                    let check = verdict(
                        payload_close(
                            first
                                .place(&mut cpu)
                                .expect("roundtrip download")
                                .dense_data()
                                .unwrap(),
                            source.dense_data().unwrap(),
                            0.0,
                        ),
                        "roundtrip_bit_equal",
                    );
                    print_rows(label("place_cuda"), "cuda", &rows, &check);
                    print_skip(label("place_cuda"), "host", "no Host counterpart");
                }
            }
            match bench(
                config,
                &mut cuda,
                "first_after_setup",
                |_: &mut CudaEngine| uploaded.place(&mut cpu),
                barrier,
            ) {
                Err(reason) => skip_row(label("place_host"), &reason),
                Ok((first, rows)) => {
                    let check = verdict(
                        payload_close(
                            first.dense_data().unwrap(),
                            source.dense_data().unwrap(),
                            0.0,
                        ),
                        "roundtrip_bit_equal",
                    );
                    print_rows(label("place_host"), "cuda", &rows, &check);
                    print_skip(label("place_host"), "host", "no Host counterpart");
                }
            }
        }

        // contract, canonical direct
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            let barrier = |engine: &mut _| {
                let _ = lhs_device.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| {
                    lhs_device.contract(
                        engine,
                        rhs_device,
                        ContractSpec::new(&[1], &[0], &[0], &[1]),
                    )
                },
                barrier,
            ) {
                Err(reason) => skip_row(label("contract_direct"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(
                                lhs.contract(
                                    engine,
                                    rhs,
                                    ContractSpec::new(&[1], &[0], &[0], &[1]),
                                )
                                .expect("Host contract"),
                            )
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host contract arm");
                    let check = verdict(
                        payload_close(
                            device_first
                                .place(&mut cpu)
                                .expect("download")
                                .dense_data()
                                .unwrap(),
                            host_first.dense_data().unwrap(),
                            tolerance,
                        ),
                        "host_value_equality",
                    );
                    print_rows(label("contract_direct"), "cuda", &device_rows, &check);
                    print_rows(label("contract_direct"), "host", &host_rows, &check);
                }
            }
        }

        // contract with a lazy-adjoint left operand; the lazy views are built
        // once as operands, outside every timed region
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            let barrier = |engine: &mut _| {
                let _ = lhs_device.norm(engine);
            };
            match lhs_device.adjoint(&mut cuda) {
                Err(error) => skip_row(label("contract_lazy_adjoint_lhs"), &error.to_string()),
                Ok(lhs_adjoint) => {
                    let host_adjoint = lhs.adjoint(&mut cpu).expect("Host adjoint");
                    match bench(
                        config,
                        &mut cuda,
                        "cold",
                        |engine: &mut _| {
                            lhs_adjoint.contract(
                                engine,
                                rhs_device,
                                ContractSpec::new(&[1], &[0], &[0], &[1]),
                            )
                        },
                        barrier,
                    ) {
                        Err(reason) => skip_row(label("contract_lazy_adjoint_lhs"), &reason),
                        Ok((device_first, device_rows)) => {
                            let (host_first, host_rows) = bench(
                                config,
                                &mut cpu,
                                "cold",
                                |engine: &mut _| {
                                    Ok::<_, Never>(
                                        host_adjoint
                                            .contract(
                                                engine,
                                                rhs,
                                                ContractSpec::new(&[1], &[0], &[0], &[1]),
                                            )
                                            .expect("Host adjoint contract"),
                                    )
                                },
                                |_: &mut _| {},
                            )
                            .expect("Host adjoint contract arm");
                            let check = verdict(
                                payload_close(
                                    device_first
                                        .place(&mut cpu)
                                        .expect("download")
                                        .dense_data()
                                        .unwrap(),
                                    host_first.dense_data().unwrap(),
                                    tolerance,
                                ),
                                "host_value_equality",
                            );
                            print_rows(
                                label("contract_lazy_adjoint_lhs"),
                                "cuda",
                                &device_rows,
                                &check,
                            );
                            print_rows(
                                label("contract_lazy_adjoint_lhs"),
                                "host",
                                &host_rows,
                                &check,
                            );
                        }
                    }
                }
            }
        }

        // compose
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            let barrier = |engine: &mut _| {
                let _ = lhs_device.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| lhs_device.compose(engine, rhs_device),
                barrier,
            ) {
                Err(reason) => skip_row(label("compose"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(lhs.compose(engine, rhs).expect("Host compose"))
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host compose arm");
                    let check = verdict(
                        payload_close(
                            device_first
                                .place(&mut cpu)
                                .expect("download")
                                .dense_data()
                                .unwrap(),
                            host_first.dense_data().unwrap(),
                            tolerance,
                        ),
                        "host_value_equality",
                    );
                    print_rows(label("compose"), "cuda", &device_rows, &check);
                    print_rows(label("compose"), "host", &host_rows, &check);
                }
            }
        }

        // structural transforms: the same public call on both targets,
        // written once per row and expanded against the device and the Host
        // receiver, so the two arms cannot drift.
        macro_rules! transform_row {
            ($name:expr, |$t:ident, $e:ident| $call:expr) => {{
                let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
                let host_source = &fixture.host[0];
                let device_source = &fixture.device[0];
                let barrier = |engine: &mut _| {
                    let _ = device_source.norm(engine);
                };
                match bench(
                    config,
                    &mut cuda,
                    "cold",
                    |engine: &mut _| {
                        let ($t, $e) = (device_source, engine);
                        $call
                    },
                    barrier,
                ) {
                    Err(reason) => skip_row(label($name), &reason),
                    Ok((device_first, device_rows)) => {
                        let (host_first, host_rows) = bench(
                            config,
                            &mut cpu,
                            "cold",
                            |engine: &mut _| {
                                Ok::<_, Never>(
                                    {
                                        let ($t, $e) = (host_source, engine);
                                        $call
                                    }
                                    .expect("Host transform"),
                                )
                            },
                            |_: &mut _| {},
                        )
                        .expect("Host transform arm");
                        let check = verdict(
                            payload_close(
                                device_first
                                    .place(&mut cpu)
                                    .expect("download")
                                    .dense_data()
                                    .unwrap(),
                                host_first.dense_data().unwrap(),
                                tolerance,
                            ),
                            "host_value_equality",
                        );
                        print_rows(label($name), "cuda", &device_rows, &check);
                        print_rows(label($name), "host", &host_rows, &check);
                    }
                }
            }};
        }
        transform_row!("permute", |t, e| t.permute(e, &[1], &[0]));
        transform_row!("braid", |t, e| t.braid(e, &[1], &[0], &[1, 2]));
        transform_row!("transpose", |t, e| t.transpose(e, &[1], &[0]));
        transform_row!("repartition", |t, e| t.repartition(e, 0));

        // scale
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            let source = &fixture.host[0];
            let source_device = &fixture.device[0];
            let barrier = |engine: &mut _| {
                let _ = source_device.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| source_device.scale(engine, factor),
                barrier,
            ) {
                Err(reason) => skip_row(label("scale"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| Ok::<_, Never>(source.scale(engine, factor).unwrap()),
                        |_: &mut _| {},
                    )
                    .expect("Host scale arm");
                    let check = verdict(
                        payload_close(
                            device_first
                                .place(&mut cpu)
                                .expect("download")
                                .dense_data()
                                .unwrap(),
                            host_first.dense_data().unwrap(),
                            tolerance,
                        ),
                        "host_value_equality",
                    );
                    print_rows(label("scale"), "cuda", &device_rows, &check);
                    print_rows(label("scale"), "host", &host_rows, &check);
                }
            }
        }

        // add, owned operands
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            let barrier = |engine: &mut _| {
                let _ = lhs_device.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| lhs_device.axpby(engine, alpha, rhs_device, beta),
                barrier,
            ) {
                Err(reason) => skip_row(label("add_owned"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(lhs.axpby(engine, alpha, rhs, beta).expect("Host add"))
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host add arm");
                    let check = verdict(
                        payload_close(
                            device_first
                                .place(&mut cpu)
                                .expect("download")
                                .dense_data()
                                .unwrap(),
                            host_first.dense_data().unwrap(),
                            tolerance,
                        ),
                        "host_value_equality",
                    );
                    print_rows(label("add_owned"), "cuda", &device_rows, &check);
                    print_rows(label("add_owned"), "host", &host_rows, &check);
                }
            }
        }

        // add, lazy-adjoint fold on both operands
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            let barrier = |engine: &mut _| {
                let _ = lhs_device.norm(engine);
            };
            match (lhs_device.adjoint(&mut cuda), rhs_device.adjoint(&mut cuda)) {
                (Err(error), _) | (_, Err(error)) => {
                    skip_row(label("add_lazy_fold"), &error.to_string())
                }
                (Ok(lhs_adjoint), Ok(rhs_adjoint)) => {
                    let host_lhs = lhs.adjoint(&mut cpu).expect("Host adjoint");
                    let host_rhs = rhs.adjoint(&mut cpu).expect("Host adjoint");
                    match bench(
                        config,
                        &mut cuda,
                        "cold",
                        |engine: &mut _| lhs_adjoint.axpby(engine, alpha, &rhs_adjoint, beta),
                        barrier,
                    ) {
                        Err(reason) => skip_row(label("add_lazy_fold"), &reason),
                        Ok((device_first, device_rows)) => {
                            let (host_first, host_rows) = bench(
                                config,
                                &mut cpu,
                                "cold",
                                |engine: &mut _| {
                                    Ok::<_, Never>(
                                        host_lhs
                                            .axpby(engine, alpha, &host_rhs, beta)
                                            .expect("Host lazy add"),
                                    )
                                },
                                |_: &mut _| {},
                            )
                            .expect("Host lazy add arm");
                            let check = verdict(
                                payload_close(
                                    device_first
                                        .place(&mut cpu)
                                        .expect("download")
                                        .materialize(&mut cpu)
                                        .expect("materialize")
                                        .dense_data()
                                        .unwrap(),
                                    host_first
                                        .materialize(&mut cpu)
                                        .expect("materialize")
                                        .dense_data()
                                        .unwrap(),
                                    tolerance,
                                ),
                                "host_value_equality",
                            );
                            print_rows(label("add_lazy_fold"), "cuda", &device_rows, &check);
                            print_rows(label("add_lazy_fold"), "host", &host_rows, &check);
                        }
                    }
                }
            }
        }

        // norm
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            let source = &fixture.host[0];
            let source_device = &fixture.device[0];
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| source_device.norm(engine),
                |_: &mut _| {},
            ) {
                Err(reason) => skip_row(label("norm"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| Ok::<_, Never>(source.norm(engine).expect("Host norm")),
                        |_: &mut _| {},
                    )
                    .expect("Host norm arm");
                    let check = verdict(
                        {
                            let (device_first, host_first): (f64, f64) =
                                (device_first.into(), host_first.into());
                            (device_first - host_first).abs()
                                <= tolerance * (1.0 + host_first.abs())
                        },
                        "host_scalar_equality",
                    );
                    print_rows(label("norm"), "cuda", &device_rows, &check);
                    print_rows(label("norm"), "host", &host_rows, &check);
                }
            }
        }

        // inner
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 2);
            let (lhs, rhs) = (&fixture.host[0], &fixture.host[1]);
            let (lhs_device, rhs_device) = (&fixture.device[0], &fixture.device[1]);
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| lhs_device.inner(engine, rhs_device),
                |_: &mut _| {},
            ) {
                Err(reason) => skip_row(label("inner"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(lhs.inner(engine, rhs).expect("Host inner"))
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host inner arm");
                    let check = verdict(
                        device_first.distance(host_first)
                            <= tolerance * (1.0 + host_first.magnitude()),
                        "host_scalar_equality",
                    );
                    print_rows(label("inner"), "cuda", &device_rows, &check);
                    print_rows(label("inner"), "host", &host_rows, &check);
                }
            }
        }

        // svd_compact
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            let source = &fixture.host[0];
            let source_device = &fixture.device[0];
            let barrier = |engine: &mut _| {
                let _ = source_device.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| source_device.svd_compact(engine, &[0], &[1]),
                barrier,
            ) {
                Err(reason) => skip_row(label("svd_compact"), &reason),
                Ok((Svd { u, s, vh }, device_rows)) => {
                    let (_, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(
                                source
                                    .svd_compact(engine, &[0], &[1])
                                    .expect("Host svd_compact"),
                            )
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host svd_compact arm");
                    let s = D::from_spectrum(&mut cuda, s);
                    let rebuilt = u
                        .compose(&mut cuda, &s)
                        .and_then(|left| left.compose(&mut cuda, &vh))
                        .expect("device SVD reconstruction")
                        .place(&mut cpu)
                        .expect("download");
                    let check = verdict(
                        payload_close(
                            rebuilt.dense_data().unwrap(),
                            source.dense_data().unwrap(),
                            tolerance,
                        ),
                        "device_reconstruction",
                    );
                    print_rows(label("svd_compact"), "cuda", &device_rows, &check);
                    print_rows(label("svd_compact"), "host", &host_rows, &check);
                }
            }
        }

        // svd_trunc: the device arm downloads only the spectrum and returns
        // device-resident factors, the Host arm returns Host factors. The
        // check places the device `s` outside the timer.
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            let source = &fixture.host[0];
            let source_device = &fixture.device[0];
            let truncation = Truncation::rank(degeneracy.max(1));
            let barrier = |engine: &mut _| {
                let _ = source_device.norm(engine);
            };
            let truncated = |engine: &mut _| -> Result<_, String> {
                source_device
                    .svd_trunc(engine, &[0], &[1], &truncation)
                    .map_err(|e| e.to_string())
            };
            match bench(config, &mut cuda, "cold", truncated, barrier) {
                Err(reason) => skip_row(label("svd_trunc"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(
                                source
                                    .svd_trunc(engine, &[0], &[1], &truncation)
                                    .expect("Host svd_trunc"),
                            )
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host truncated SVD arm");
                    let kept = device_first
                        .0
                        .s
                        .place(&mut cpu)
                        .expect("device s on the host")
                        .diagview(&mut cpu)
                        .expect("kept spectrum");
                    let expected_kept = host_first
                        .0
                        .s
                        .diagview(&mut cpu)
                        .expect("Host kept spectrum");
                    let kept_match = kept.len() == expected_kept.len()
                        && kept.iter().zip(&expected_kept).all(|(actual, expected)| {
                            actual.values.len() == expected.values.len()
                                && actual.values.iter().zip(&expected.values).all(
                                    |(&actual, &expected)| {
                                        let (actual, expected): (f64, f64) =
                                            (actual.into(), expected.into());
                                        (actual - expected).abs()
                                            <= tolerance * (1.0 + expected.abs())
                                    },
                                )
                        });
                    let check = verdict(
                        kept_match
                            && (device_first.1.error - host_first.1.error).abs()
                                <= tolerance * (1.0 + host_first.1.error.abs()),
                        "host_spectrum_and_discard_weight",
                    );
                    print_rows(label("svd_trunc"), "cuda", &device_rows, &check);
                    print_rows(label("svd_trunc"), "host", &host_rows, &check);
                }
            }
        }

        // eigh_full, on the Hermitian fixture
        {
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
            match (&fixture.hermitian_host, &fixture.hermitian_device) {
                (Some(source), Some(source_device)) => {
                    let barrier = |engine: &mut _| {
                        let _ = source_device.norm(engine);
                    };
                    match bench(
                        config,
                        &mut cuda,
                        "cold",
                        |engine: &mut _| {
                            source_device.eigh_full(
                                engine,
                                &[0],
                                &[1],
                                symtn::typed::HermitianTol::DEFAULT,
                            )
                        },
                        barrier,
                    ) {
                        Err(reason) => skip_row(label("eigh_full"), &reason),
                        Ok((Eigh { d, v }, device_rows)) => {
                            let (_, host_rows) = bench(
                                config,
                                &mut cpu,
                                "cold",
                                |engine: &mut _| {
                                    Ok::<_, Never>(
                                        source
                                            .eigh_full(
                                                engine,
                                                &[0],
                                                &[1],
                                                symtn::typed::HermitianTol::DEFAULT,
                                            )
                                            .expect("Host eigh_full"),
                                    )
                                },
                                |_: &mut _| {},
                            )
                            .expect("Host eigh_full arm");
                            let d = D::from_spectrum(&mut cuda, d);
                            let rebuilt = v
                                .compose(&mut cuda, &d)
                                .and_then(|left| {
                                    v.adjoint(&mut cuda)
                                        .and_then(|adjoint| left.compose(&mut cuda, &adjoint))
                                })
                                .expect("device EIGH reconstruction")
                                .place(&mut cpu)
                                .expect("download");
                            let check = verdict(
                                payload_close(
                                    rebuilt.dense_data().unwrap(),
                                    source.dense_data().unwrap(),
                                    tolerance,
                                ),
                                "device_reconstruction",
                            );
                            print_rows(label("eigh_full"), "cuda", &device_rows, &check);
                            print_rows(label("eigh_full"), "host", &host_rows, &check);
                        }
                    }
                }
                _ => skip_row(label("eigh_full"), "Hermitian fixture unavailable"),
            }
        }

        // canonical three-tensor network chain
        {
            let chain = Network::new(
                vec![vec!["p", "q"], vec!["q", "r"], vec!["r", "s"]],
                vec![false, false, false],
                vec![1, 1, 1],
                vec!["p", "s"],
                Some(1),
            )
            .expect("chain network");
            let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 3);
            let (a, b, c) = (&fixture.host[0], &fixture.host[1], &fixture.host[2]);
            let (ad, bd, cd) = (&fixture.device[0], &fixture.device[1], &fixture.device[2]);
            let barrier = |engine: &mut _| {
                let _ = ad.norm(engine);
            };
            match bench(
                config,
                &mut cuda,
                "cold",
                |engine: &mut _| chain.contract(engine, &[ad, bd, cd]),
                barrier,
            ) {
                Err(reason) => skip_row(label("network_chain3"), &reason),
                Ok((device_first, device_rows)) => {
                    let (host_first, host_rows) = bench(
                        config,
                        &mut cpu,
                        "cold",
                        |engine: &mut _| {
                            Ok::<_, Never>(chain.contract(engine, &[a, b, c]).expect("Host chain"))
                        },
                        |_: &mut _| {},
                    )
                    .expect("Host chain arm");
                    let check = verdict(
                        payload_close(
                            device_first
                                .place(&mut cpu)
                                .expect("download")
                                .dense_data()
                                .unwrap(),
                            host_first.dense_data().unwrap(),
                            tolerance,
                        ),
                        "host_value_equality",
                    );
                    print_rows(label("network_chain3"), "cuda", &device_rows, &check);
                    print_rows(label("network_chain3"), "host", &host_rows, &check);
                }
            }
        }
    }

    /// `qr_compact` rows, kept apart from `run_dtype` and real-payload only so
    /// the pinned baseline CSVs keep their row set; device QR itself admits
    /// every `CudaFactorizationPayload`.
    fn run_qr<R, D>(
        config: &Config,
        provider: &str,
        family: &str,
        blocks: usize,
        degeneracy: usize,
        space: &GradedSpace<R>,
    ) where
        R: TypedSectorAdmission<
                Sector = <R as symtn::sector::SectorCodec>::Sector,
                Error = FusionAlgebraError,
                Mode = MultiplicityFreeAdmissionMode,
            > + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec
            + Send
            + Sync
            + 'static,
        D: HarnessScalar,
    {
        let labels = Labels {
            provider,
            dtype: D::NAME,
            family,
            blocks,
            degeneracy,
            operation: "qr_compact",
        };
        let (fixture, mut cpu, mut cuda) = fixture::<R, D>(config, space, 1);
        let source = &fixture.host[0];
        let source_device = &fixture.device[0];
        let barrier = |engine: &mut _| {
            let _ = source_device.norm(engine);
        };
        match bench(
            config,
            &mut cuda,
            "cold",
            |engine: &mut _| source_device.qr_compact(engine, &[0], &[1]),
            barrier,
        ) {
            Err(reason) => skip_row(labels, &reason),
            Ok((Qr { q, r }, device_rows)) => {
                let (_, host_rows) = bench(
                    config,
                    &mut cpu,
                    "cold",
                    |engine: &mut _| {
                        Ok::<_, Never>(
                            source
                                .qr_compact(engine, &[0], &[1])
                                .expect("Host qr_compact"),
                        )
                    },
                    |_: &mut _| {},
                )
                .expect("Host qr_compact arm");
                let rebuilt = q
                    .compose(&mut cuda, &r)
                    .expect("device QR reconstruction")
                    .place(&mut cpu)
                    .expect("download");
                let check = verdict(
                    payload_close(
                        rebuilt.dense_data().unwrap(),
                        source.dense_data().unwrap(),
                        D::CHECK_TOLERANCE,
                    ),
                    "device_reconstruction",
                );
                print_rows(labels, "cuda", &device_rows, &check);
                print_rows(labels, "host", &host_rows, &check);
            }
        }
    }

    macro_rules! provider_rows {
        ($config:expr, $name:literal, $build:expr) => {{
            for (index, family) in FAMILIES.iter().enumerate() {
                let blocks = $config.blocks[index];
                let degeneracy = $config.degeneracy[index];
                let space = ($build)(blocks, degeneracy);
                if $config.precision.double() {
                    run_dtype::<_, f64>($config, $name, family, blocks, degeneracy, &space);
                    run_qr::<_, f64>($config, $name, family, blocks, degeneracy, &space);
                    run_dtype::<_, Complex64>($config, $name, family, blocks, degeneracy, &space);
                }
                // Single precision. Under `--precision all` these rows
                // follow the double rows of the same provider and size index,
                // so the two lanes interleave; the baseline row order is only
                // reproduced by the default `--precision double`.
                if $config.precision.single() {
                    run_dtype::<_, f32>($config, $name, family, blocks, degeneracy, &space);
                    run_qr::<_, f32>($config, $name, family, blocks, degeneracy, &space);
                    run_dtype::<_, Complex32>($config, $name, family, blocks, degeneracy, &space);
                }
            }
        }};
    }

    fn run_all(config: &Config) {
        provider_rows!(config, "U1", |blocks: usize, degeneracy: usize| {
            GradedSpace::new(
                U1FusionRule,
                (0..blocks).map(|index| (charge(index as i64), degeneracy)),
            )
            .expect("U(1) fixture leg")
        });
        provider_rows!(config, "fZ2", |_blocks: usize, degeneracy: usize| {
            // Fermion parity has exactly two irreps, so the realized block
            // count of this provider is 2 in both families. That is a provider
            // capability, not a size decision made by the harness.
            GradedSpace::new(
                FermionParityFusionRule,
                [
                    (FermionParityIrrep::EVEN, degeneracy),
                    (FermionParityIrrep::ODD, degeneracy),
                ],
            )
            .expect("fZ2 fixture leg")
        });
        provider_rows!(config, "SU2", |blocks: usize, degeneracy: usize| {
            GradedSpace::new(
                su2_rule(),
                (0..blocks).map(|index| (su2_irrep(index), degeneracy)),
            )
            .expect("SU(2) fixture leg")
        });
        provider_rows!(config, "U1xfZ2", |blocks: usize, degeneracy: usize| {
            GradedSpace::new(
                symtn_core::ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
                (0..blocks).map(|index| {
                    (
                        ProductSector::new(
                            if index % 2 == 0 {
                                FermionParityIrrep::EVEN
                            } else {
                                FermionParityIrrep::ODD
                            },
                            U1Irrep::new((index / 2) as i32).unwrap(),
                        ),
                        degeneracy,
                    )
                }),
            )
            .expect("fZ2 x U(1) fixture leg")
        });
    }
}
