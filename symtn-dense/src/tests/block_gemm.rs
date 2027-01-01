//! The native block GEMM kernel through the public batch entries: values
//! against an independent column-major triple loop for every scalar, op
//! lowering, engine width and batch policy; one plan lookup per distinct
//! geometry; members of a stack against the same oracle; rejections before any write; zero-depth jobs that only scale
//! their destination; and the geometry-plan cache (a hit is the rebuilt plan, every key
//! field separates entries, a disabled or rejecting cache builds per lookup,
//! concurrent misses build once).

use super::*;
use crate::block_kernel::gemm::{erased_grant, erased_plan, Geometry};
use tcontract_exec::{BatchPolicy, BatchStrategy, WorkModel};
use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};

trait Scalar: Copy + PartialEq + std::fmt::Debug + 'static {
    const TOL: f64;
    fn make(value: Complex64) -> Self;
    fn wide(self) -> Complex64;
    fn dense(value: Complex64) -> DenseScalar;
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_>;
}

macro_rules! scalar {
    ($ty:ty, $variant:ident, $tol:expr, |$v:ident| $make:expr, |$s:ident| $wide:expr) => {
        impl Scalar for $ty {
            const TOL: f64 = $tol;
            fn make($v: Complex64) -> Self {
                $make
            }
            fn wide(self) -> Complex64 {
                let $s = self;
                $wide
            }
            fn dense(value: Complex64) -> DenseScalar {
                DenseScalar::$variant(Self::make(value))
            }
            fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
                DenseWrite::$variant(view)
            }
            fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
                DenseRead::$variant(view)
            }
        }
    };
}
scalar!(f32, F32, 1e-3, |v| v.re as f32, |s| c64(s as f64, 0.0));
scalar!(f64, F64, 1e-11, |v| v.re, |s| c64(s, 0.0));
scalar!(
    Complex32,
    C32,
    1e-3,
    |v| Complex32::new(v.re as f32, v.im as f32),
    |s| c64(s.re as f64, s.im as f64)
);
scalar!(Complex64, C64, 1e-11, |v| v, |s| s);

/// `op(X)[r, c]` of a job operand stored at `offset`: Identity is
/// column-major `rows x cols`, Transpose/Adjoint read the `cols x rows`
/// column-major storage transposed, and Adjoint conjugates.
fn element(
    data: &[Complex64],
    offset: usize,
    shape: [usize; 2],
    at: [usize; 2],
    op: MatrixOp,
) -> Complex64 {
    let [rows, cols] = shape;
    let [r, c] = at;
    match op {
        MatrixOp::Identity => data[offset + r + rows * c],
        MatrixOp::Transpose => data[offset + c + cols * r],
        MatrixOp::Adjoint => data[offset + c + cols * r].conj(),
    }
}

/// `alpha op(A) op(B) + beta D` per job by scalar loops on wide values;
/// `beta == 0` overwrites, and untouched elements keep their value.
#[allow(clippy::too_many_arguments)]
fn oracle(
    jobs: &[DenseGemmBatchJob],
    base: [usize; 3],
    out: &[Complex64],
    lhs: &[Complex64],
    rhs: &[Complex64],
    ops: [MatrixOp; 2],
    alpha: Complex64,
    beta: Complex64,
) -> Vec<Complex64> {
    let mut want = out.to_vec();
    for job in jobs {
        let (m, k, n) = (job.rows, job.contracted, job.cols);
        for j in 0..n {
            for i in 0..m {
                let sum = (0..k)
                    .map(|p| {
                        element(lhs, base[1] + job.lhs_offset, [m, k], [i, p], ops[0])
                            * element(rhs, base[2] + job.rhs_offset, [k, n], [p, j], ops[1])
                    })
                    .sum::<Complex64>();
                let at = base[0] + job.dst_offset + i + m * j;
                want[at] = if beta == c64(0.0, 0.0) {
                    alpha * sum
                } else {
                    alpha * sum + beta * out[at]
                };
            }
        }
    }
    want
}

fn value(i: usize, salt: f64) -> Complex64 {
    let x = i as f64 + salt;
    c64((0.37 * x).sin(), (0.11 * x).cos())
}

/// Runs `jobs` as one public batch call (identity entry when both ops are
/// Identity) and returns the result and the geometry plans looked up.
#[allow(clippy::too_many_arguments)]
fn run<T: Scalar>(
    engine: &mut CpuEngine,
    jobs: &[DenseGemmBatchJob],
    base: [usize; 3],
    out: &mut [T],
    lhs: &[T],
    rhs: &[T],
    ops: [MatrixOp; 2],
    alpha: Complex64,
    beta: Complex64,
) -> (Result<(), DenseError>, usize) {
    let mut executor = DefaultDenseExecutor::new();
    let shapes = [
        out.len() - base[0],
        lhs.len() - base[1],
        rhs.len() - base[2],
    ];
    let runs = strided_batch_runs(jobs);
    let recording = crate::probe::record();
    let result = executor.matmul_batch_axpby_into(
        engine,
        T::write(DenseViewMut::new(out, &shapes[..1], &[1], base[0]).unwrap()),
        T::read(DenseView::new(lhs, &shapes[1..2], &[1], base[1]).unwrap()),
        T::read(DenseView::new(rhs, &shapes[2..], &[1], base[2]).unwrap()),
        jobs,
        &runs,
        1,
        [0; 3],
        [ops[0], ops[1]],
        T::dense(alpha),
        T::dense(beta),
    );
    (result, recording.get(crate::probe::Event::GemmPlanLookup))
}

/// Heterogeneous, non-affine jobs with repeated geometries, gaps, outputs
/// out of job order, a zero-`k` job (`beta D` only) and a zero-`m` job.
fn mixed_jobs() -> (Vec<DenseGemmBatchJob>, usize) {
    let shapes = [
        (3, 4, 2),
        (2, 5, 3),
        (3, 4, 2),
        (4, 1, 5),
        (2, 5, 3),
        (3, 0, 2),
        (0, 3, 2),
        (3, 4, 2),
    ];
    // Destinations reversed with a one-element gap.
    let mut dst = shapes.iter().map(|&(m, _, n)| m * n + 1).sum::<usize>();
    let (mut lhs, mut rhs) = (1, 2);
    let jobs = shapes
        .iter()
        .map(|&(m, k, n)| {
            dst -= m * n + 1;
            let job = batch_job((m, k, n), (dst, lhs, rhs));
            lhs += m * k + 2;
            rhs += k * n + 1;
            job
        })
        .collect();
    // Distinct (m, k, n) without the duplicates: 3x4x2, 2x5x3, 4x1x5, 3x0x2, 0x3x2.
    (jobs, 5)
}

fn check<T: Scalar>(engine: &mut CpuEngine, ops: [MatrixOp; 2], beta: Complex64, label: &str) {
    let (jobs, geometries) = mixed_jobs();
    let base = [2, 1, 3];
    let len = |f: fn(&DenseGemmBatchJob) -> usize| jobs.iter().map(f).max().unwrap() + 4;
    let out_len = base[0] + len(|j| j.dst_offset + j.rows * j.cols);
    let lhs_len = base[1] + len(|j| j.lhs_offset + j.rows * j.contracted);
    let rhs_len = base[2] + len(|j| j.rhs_offset + j.contracted * j.cols);
    let lhs: Vec<T> = (0..lhs_len).map(|i| T::make(value(i, 0.5))).collect();
    let rhs: Vec<T> = (0..rhs_len).map(|i| T::make(value(i, 7.0))).collect();
    let initial: Vec<T> = (0..out_len).map(|i| T::make(value(i, 3.0))).collect();
    let wide = |v: &[T]| v.iter().map(|x| x.wide()).collect::<Vec<_>>();
    let alpha = c64(0.75, -0.5);
    let alpha = T::make(alpha).wide();
    let beta = T::make(beta).wide();
    let want = oracle(
        &jobs,
        base,
        &wide(&initial),
        &wide(&lhs),
        &wide(&rhs),
        ops,
        alpha,
        beta,
    );
    let mut out = initial.clone();
    let (result, looked_up) = run(engine, &jobs, base, &mut out, &lhs, &rhs, ops, alpha, beta);
    result.unwrap();
    assert_eq!(
        looked_up, geometries,
        "{label}: one lookup per distinct geometry"
    );
    for (index, (found, want)) in wide(&out).iter().zip(&want).enumerate() {
        assert!(
            (found - want).norm() <= T::TOL * (1.0 + want.norm()),
            "{label}: element {index}: {found} vs {want}"
        );
    }
}

/// One stacked fixture: a member's jobs, the member lengths and the operands
/// of `members` members, with every destination element NaN when `poisoned`.
struct Stack<T> {
    jobs: Vec<DenseGemmBatchJob>,
    members: usize,
    strides: [usize; 3],
    out: Vec<T>,
    lhs: Vec<T>,
    rhs: Vec<T>,
}

impl<T: Scalar> Stack<T> {
    fn new(
        (jobs, strides): (Vec<DenseGemmBatchJob>, [usize; 3]),
        members: usize,
        poisoned: bool,
    ) -> Self {
        let fill = |stride: usize, salt: f64| -> Vec<T> {
            // A member past the last one stays untouched.
            (0..stride * (members + 1))
                .map(|i| T::make(value(i, salt)))
                .collect()
        };
        let mut out = fill(strides[0], 3.0);
        if poisoned {
            out.fill(T::make(c64(f64::NAN, f64::NAN)));
        }
        Self {
            jobs,
            members,
            strides,
            out,
            lhs: fill(strides[1], 0.5),
            rhs: fill(strides[2], 7.0),
        }
    }

    fn submit(
        &mut self,
        executor: &mut dyn DenseExecutor,
        engine: &mut CpuEngine,
        ops: [MatrixOp; 2],
        [alpha, beta]: [Complex64; 2],
    ) -> Result<(), DenseError> {
        let lens = [self.out.len(), self.lhs.len(), self.rhs.len()];
        executor.matmul_batch_axpby_into(
            engine,
            T::write(DenseViewMut::new(&mut self.out, &lens[..1], &[1], 0).unwrap()),
            T::read(DenseView::new(&self.lhs, &lens[1..2], &[1], 0).unwrap()),
            T::read(DenseView::new(&self.rhs, &lens[2..], &[1], 0).unwrap()),
            &self.jobs,
            &strided_batch_runs(&self.jobs),
            self.members,
            self.strides,
            ops,
            T::dense(alpha),
            T::dense(beta),
        )
    }

    /// Runs the stack and compares every element with [`oracle`] over the
    /// jobs written out per member.
    fn check(
        mut self,
        executor: &mut dyn DenseExecutor,
        engine: &mut CpuEngine,
        ops: [MatrixOp; 2],
        scales: [Complex64; 2],
        label: &str,
    ) {
        let wide = |v: &[T]| v.iter().map(|x| x.wide()).collect::<Vec<_>>();
        let scales = scales.map(|scale| T::make(scale).wide());
        let listed: Vec<_> = (0..self.members)
            .flat_map(|i| {
                let [dst, lhs, rhs] = self.strides.map(|stride| i * stride);
                self.jobs.iter().map(move |job| DenseGemmBatchJob {
                    dst_offset: job.dst_offset + dst,
                    lhs_offset: job.lhs_offset + lhs,
                    rhs_offset: job.rhs_offset + rhs,
                    ..*job
                })
            })
            .collect();
        let (out, lhs, rhs) = (wide(&self.out), wide(&self.lhs), wide(&self.rhs));
        let want = oracle(&listed, [0; 3], &out, &lhs, &rhs, ops, scales[0], scales[1]);
        self.submit(executor, engine, ops, scales).unwrap();
        for (index, (found, want)) in wide(&self.out).iter().zip(&want).enumerate() {
            assert!(
                (found.is_nan() && want.is_nan())
                    || (found - want).norm() <= T::TOL * (1.0 + want.norm()),
                "{label}: element {index}: {found} vs {want}"
            );
        }
        // A block without a product, overwritten, is +0.0.
        let out = wide(&self.out);
        for job in listed.iter().filter(|job| job.contracted == 0) {
            let block = &out[job.dst_offset..][..job.rows * job.cols];
            let positive = |x: &Complex64| x.re.is_sign_positive() && x.im.is_sign_positive();
            assert!(
                scales[1] != c64(0.0, 0.0) || block.iter().all(positive),
                "{label}: {block:?}"
            );
        }
    }
}

/// `r` equal 2x3x2 blocks `steps` apart as `[dst, lhs, rhs]`, a zero-depth
/// block after each destination, and `slack` elements after the last block.
fn repeated_jobs(
    r: usize,
    steps: [usize; 3],
    slack: usize,
) -> (Vec<DenseGemmBatchJob>, [usize; 3]) {
    let at = |i: usize| (i * steps[0], i * steps[1], i * steps[2]);
    let products = (0..r).map(|i| batch_job((2, 3, 2), at(i)));
    let scaled = (0..r).map(|i| batch_job((3, 0, 1), (4 + i * steps[0], 0, 0)));
    let strides = steps.map(|step| r * step + slack);
    (products.chain(scaled).collect(), strides)
}

/// What: a member batch is every member's own batch, whatever the kernel
/// chooses: unequal blocks with gaps, zero extents and out-of-order
/// destinations; equal blocks filling the member (the kernel's longer batch
/// axis) and equal blocks that do not; order-1 blocks; more, as many and fewer
/// members than lanes; every scalar, policy and `beta`, a zero of either sign
/// overwriting NaN. Elements outside the blocks and members keep their value.
#[test]
fn members_match_the_dense_oracle() {
    let (jobs, _) = mixed_jobs();
    let mixed = (jobs, [64, 77, 75]);
    let padded = |strides| (repeated_jobs(3, [8, 7, 6], 0).0, strides);
    let tiny = (0..3).map(|i| batch_job((1, 1, 1), (i, 2 - i, i)));
    let fixtures = [
        ("unequal", mixed),
        ("equal parts", repeated_jobs(3, [8, 7, 6], 0)),
        // Divisible strides, but the next member does not continue the run.
        ("member slack", repeated_jobs(3, [8, 7, 6], 3)),
        ("indivisible strides", repeated_jobs(2, [8, 7, 6], 1)),
        // One operand each whose next member does not continue the run.
        ("padded destination", padded([27, 21, 18])),
        ("padded lhs", padded([24, 24, 18])),
        ("padded rhs", padded([24, 21, 21])),
        ("order 1", (tiny.collect(), [3, 3, 3])),
    ];
    fn check<T: Scalar>(
        engine: &mut CpuEngine,
        fixture: &(Vec<DenseGemmBatchJob>, [usize; 3]),
        members: usize,
        label: &str,
    ) {
        let zero = c64(0.0, 0.0);
        let adjoint = [MatrixOp::Adjoint, MatrixOp::Transpose];
        for (ops, beta) in [
            ([MatrixOp::Identity; 2], zero),
            ([MatrixOp::Identity; 2], -zero),
            ([MatrixOp::Identity; 2], c64(1.0, 0.0)),
            (adjoint, zero),
            (adjoint, c64(-0.25, 0.125)),
        ] {
            let label = format!("{label} {members} members {ops:?} beta={beta}");
            let scales = [c64(0.75, -0.5), beta];
            Stack::<T>::new(fixture.clone(), members, beta == zero).check(
                &mut DefaultDenseExecutor::new(),
                engine,
                ops,
                scales,
                &label,
            );
        }
    }
    // A dispatch costs as much as 60000 flops, on any host: the lane choice then
    // depends on the blocks alone. Some stacks of the coarse blocks get lanes
    // that end inside a member, which then run its blocks one by one, and the
    // heavy blocks are placed beside the small one. The 8 lanes are more than
    // two members have equal parts.
    let coarse = packed_jobs(&[(40, 36, 40), (8, 8, 8), (24, 30, 20), (16, 16, 16)]);
    let heavy = packed_jobs(&[(96, 96, 96), (90, 90, 90), (6, 6, 6)]);
    let dispatch = 60_000.0 * tcontract::ns_per_flop() * 1e-9;
    let row = WidthCosts::flat(std::time::Duration::from_secs_f64(dispatch));
    let priced = [4, 8].map(|threads| {
        let pool = crate::Pool::builder()
            .threads(threads)
            .dispatch_costs(DispatchCosts::new(row, row, row))
            .build()
            .unwrap();
        let outer = BatchPolicy::new(BatchStrategy::Outer);
        let engine = CpuEngine::new(pool).with_batch_policy(outer);
        (format!("{threads} threads Outer, fixed dispatch"), engine)
    });
    for (name, mut engine) in engines().into_iter().chain(priced) {
        for members in [3, 5] {
            let label = format!("{name} coarse");
            check::<f64>(&mut engine, &coarse, members, &label);
            check::<Complex32>(&mut engine, &coarse, members, &label);
        }
        check::<f64>(&mut engine, &heavy, 2, &format!("{name} heavy"));
        for (fixture, jobs) in &fixtures {
            let label = format!("{name} {fixture}");
            for members in [0, 1, 2, 17] {
                check::<f32>(&mut engine, jobs, members, &label);
                check::<f64>(&mut engine, jobs, members, &label);
                check::<Complex32>(&mut engine, jobs, members, &label);
                check::<Complex64>(&mut engine, jobs, members, &label);
            }
            // Several cache windows of members.
            Stack::<f64>::new(jobs.clone(), 6007, true).check(
                &mut DefaultDenseExecutor::new(),
                &mut engine,
                [MatrixOp::Identity; 2],
                [c64(1.0, 0.0), c64(0.0, 0.0)],
                &label,
            );
        }
    }
}

/// The serial time of a block of `mkn`, as the lanes estimate it.
fn serial_time<T: Scalar + tcontract::api::Scalar>(
    mkn: (usize, usize, usize),
) -> std::time::Duration {
    let job = batch_job(mkn, (0, 0, 0));
    let flops = 2.0 * crate::block_kernel::gemm::work::<T>(&job);
    std::time::Duration::from_secs_f64(flops * tcontract::ns_per_flop() * 1e-9)
}

/// `threads` threads whose dispatch costs `dispatch` on any host.
fn threaded(threads: usize, dispatch: std::time::Duration) -> CpuEngine {
    let row = WidthCosts::flat(dispatch);
    let pool = crate::Pool::builder()
        .threads(threads)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    CpuEngine::new(pool)
}

/// Rows of an `n`-column block just larger than one cache tile.
fn rows_past_a_tile<T>(n: usize) -> usize {
    crate::LaneGemm::tile_bytes() / (n * size_of::<T>()) + 1
}

/// What: four equal blocks of a tensor, each larger than a cache tile and kept
/// on one thread by its provider, run on more lanes than there are blocks and
/// match the dense oracle, for every pair of ops, with `beta` complex and with
/// zero overwriting NaN; also where the work model fans out only from more
/// items than there are blocks.
#[test]
fn a_tensors_large_blocks_run_on_more_lanes_than_blocks() {
    let mkn = (rows_past_a_tile::<Complex64>(9), 2, 9);
    let jobs = packed_jobs(&[mkn; 4]);
    let ops = [MatrixOp::Identity, MatrixOp::Transpose, MatrixOp::Adjoint];
    // A block below one dispatch and a half is not worth dividing to its
    // provider, while the four together are worth the lanes.
    let dispatch = serial_time::<Complex64>(mkn) * 3 / 4;
    for min_items in [2, 8] {
        let policy =
            BatchPolicy::default().with_model(WorkModel::default().with_min_items(min_items));
        let mut engine = threaded(8, dispatch).with_batch_policy(policy);
        for (ops, beta) in ops
            .into_iter()
            .flat_map(|a| ops.map(|b| [a, b]))
            .flat_map(|ops| [c64(0.0, 0.0), c64(-0.25, 0.125)].map(|beta| (ops, beta)))
        {
            let label = format!("from {min_items} items {ops:?} beta={beta}");
            let recording = crate::probe::record();
            Stack::<Complex64>::new(jobs.clone(), 1, beta == c64(0.0, 0.0)).check(
                &mut DefaultDenseExecutor::new(),
                &mut engine,
                ops,
                [c64(0.75, -0.5), beta],
                &label,
            );
            let lanes = recording.get(crate::probe::Event::BlockLanes);
            // Why asked: tcontract may decide the width from times fitted to
            // the host's CPU, and a block it widens on its lane stays whole.
            // A lane's share is the placement's choice, so only an answer
            // common to every share above one slot decides.
            let plan = erased_plan::<Complex64>(Geometry::new(&jobs.0[0], ops).unwrap()).unwrap();
            let widths: Vec<usize> = engine
                .with_contraction_exec(|exec, _, _| {
                    let width = |budget| erased_grant(&*plan, exec, budget, c64(0.75, -0.5));
                    Ok((2..=exec.budget()).map(width).collect())
                })
                .unwrap();
            let more = lanes > jobs.0.len();
            if widths.iter().all(|&width| width == 1) {
                assert!(more, "{label}: {lanes} lanes, provider widths {widths:?}");
            } else if widths.iter().all(|&width| width > 1) {
                assert!(!more, "{label}: {lanes} lanes, provider widths {widths:?}");
            }
        }
    }
}

/// What: on eight threads, equal blocks above a cache tile, some over several
/// 2 MiB pages, give the same bits in new memory and in memory in use, with
/// values whose sums round. New memory gathers the pieces by block and page:
/// blocks of one page take a lane each at most, blocks of several pages more
/// lanes than there are blocks, and small blocks within one page several.
#[test]
fn a_new_destination_changes_no_bit() {
    let page = (2 << 20) / size_of::<f64>();
    let serve = |blocks: &[(usize, usize, usize)], new_memory: bool| {
        let (jobs, [dst, lhs, rhs]) = packed_jobs(blocks);
        let wave = |len: usize, salt: f64| -> Vec<f64> {
            (0..len).map(|i| (i as f64 * 0.7 + salt).sin()).collect()
        };
        let (left, right) = (wave(lhs, 1.0), wave(rhs, 5.0));
        // The destination starts at a page.
        let mut out = vec![0.0_f64; dst + page];
        let start = (page - out.as_ptr() as usize / size_of::<f64>() % page) % page;
        let lens = [dst, lhs, rhs];
        let mut output = DenseViewMut::new(&mut out, &lens[..1], &[1], start).unwrap();
        if new_memory {
            output = output.in_new_memory();
        }
        let recording = crate::probe::record();
        DefaultDenseExecutor::new()
            .matmul_batch_axpby_into(
                &mut threaded(8, serial_time::<f64>(blocks[0]) * 3 / 4),
                DenseWrite::F64(output),
                DenseRead::F64(DenseView::new(&left, &lens[1..2], &[1], 0).unwrap()),
                DenseRead::F64(DenseView::new(&right, &lens[2..], &[1], 0).unwrap()),
                &jobs,
                &strided_batch_runs(&jobs),
                1,
                [0; 3],
                [MatrixOp::Identity; 2],
                DenseScalar::F64(1.0),
                DenseScalar::F64(0.0),
            )
            .unwrap();
        let lanes = recording.get(crate::probe::Event::BlockLanes);
        let written = out[start..start + dst].iter();
        let bits: Vec<u64> = written.map(|x| x.to_bits()).collect();
        (bits, lanes)
    };
    // Both memory states: the bits agree, and each state's lanes.
    let lanes = |blocks: &[(usize, usize, usize)]| {
        let ((kept, used), (new, first)) = (serve(blocks, false), serve(blocks, true));
        assert!(kept == new, "{blocks:?}: the bits differ");
        assert!(kept.iter().any(|&x| x != 0));
        (used, first)
    };
    // One block of each has a row less, so that they are no strided run.
    let several = |count: usize, (rows, k, n): (usize, usize, usize)| {
        let mut blocks = vec![(rows, k, n); count];
        blocks[count - 1].0 -= 1;
        blocks
    };
    for rows in [rows_past_a_tile::<f64>(9), page / 2] {
        // At two contracted elements a cut elsewhere rounds otherwise on
        // AArch64: this fails there for pieces of another size.
        lanes(&several(3, (rows, 2, 9)));
    }
    let (_, first) = lanes(&several(4, (page / 64, 2, 64)));
    assert!(first <= 4, "{first} lanes for four pages");
    // Why "if": only blocks that are cut use that many lanes in memory in use,
    // and a block that its provider widens on its lane stays whole.
    //
    // One gathering per block would leave four lanes, and one per 64 MiB five,
    // where these 32 MiB cross such a boundary.
    let (used, first) = lanes(&several(4, (page / 16, 2, 64)));
    if used > 5 {
        assert!(first > 5, "{first} lanes for four blocks of four pages");
    }
    // Eight blocks within one page, each as heavy as one of four pages.
    let mut blocks = vec![(64, page / 512, 64); 8];
    blocks.push((page / 16, 2, 64));
    let (used, first) = lanes(&blocks);
    if used > 5 {
        assert!(first > 5, "{first} lanes for eight blocks in one page");
    }
}

/// What: a serial member batch inside one cache window (at most 30 kB here)
/// is one provider call per nonempty job, a larger one batches members all the
/// same, and at most two member axes are looked up per geometry.
#[test]
fn a_member_batch_is_one_provider_call_per_job_and_window() {
    let (jobs, geometries) = mixed_jobs();
    let nonempty = jobs.iter().filter(|job| job.rows * job.cols != 0).count();
    for members in [2, 17, 6007] {
        let mut stack = Stack::<f64>::new((jobs.clone(), [64, 77, 75]), members, false);
        let recording = crate::probe::record();
        stack
            .submit(
                &mut DefaultDenseExecutor::new(),
                &mut CpuEngine::serial(),
                [MatrixOp::Identity; 2],
                [c64(1.0, 0.0), c64(0.0, 0.0)],
            )
            .unwrap();
        let looked_up = recording.get(crate::probe::Event::GemmPlanLookup);
        assert!(
            [geometries, 2 * geometries].contains(&looked_up),
            "{members}"
        );
        let calls = recording.get(crate::probe::Event::GemmCall);
        if members < 100 {
            assert_eq!(calls, nonempty, "{members}");
        } else {
            assert!(calls * 10 < members * nonempty, "{members}: {calls}");
        }
    }
}

/// What: a job reaching past its member, members past a buffer and an
/// overlap within a member are refused before any write.
#[test]
fn malformed_member_batches_write_nothing() {
    let block = |dst| batch_job((2, 1, 2), (dst, 0, 0));
    for (what, jobs, members, strides) in [
        ("lhs past its member", vec![block(0)], 3, [4, 1, 2]),
        ("output past its member", vec![block(1)], 3, [4, 2, 2]),
        ("5 members of 4", vec![block(0)], 5, [4, 2, 2]),
        ("overlap", vec![block(0), block(3)], 2, [8, 2, 2]),
        ("overflow", vec![block(0)], usize::MAX, [4, 2, 2]),
        // Refused though it leaves nothing to compute.
        (
            "empty output past isize",
            vec![batch_job((0, 0, usize::MAX), (0, 0, 0))],
            2,
            [4, 2, 2],
        ),
    ] {
        let mut stack = Stack::<f64>::new((jobs, [4, 2, 2]), 3, false);
        (stack.members, stack.strides) = (members, strides);
        let before = stack.out.clone();
        let refused = stack.submit(
            &mut DefaultDenseExecutor::new(),
            &mut CpuEngine::serial(),
            [MatrixOp::Identity; 2],
            [c64(1.0, 0.0), c64(0.0, 0.0)],
        );
        assert!(refused.is_err(), "{what}");
        assert_eq!(stack.out, before, "{what}");
    }
}

fn engines() -> Vec<(String, CpuEngine)> {
    let pool = |threads| crate::Pool::builder().threads(threads).build().unwrap();
    let mut engines = vec![("serial".to_string(), CpuEngine::serial())];
    // Auto at several widths: placement and provider widths follow the
    // budget, and results agree with the oracle within the dtype tolerance
    // at every one (a provider may reduce in another order at another
    // width, so equality across widths is not promised).
    for threads in [2, 3, 8] {
        engines.push((
            format!("{threads} threads Auto"),
            CpuEngine::new(pool(threads)),
        ));
    }
    for policy in [
        BatchPolicy::default(),
        BatchPolicy::new(BatchStrategy::Outer),
        BatchPolicy::new(BatchStrategy::Inner),
        BatchPolicy::new(BatchStrategy::Split {
            lanes: std::num::NonZeroUsize::new(2).unwrap(),
        }),
    ] {
        engines.push((
            format!("4 threads {:?}", policy.strategy),
            CpuEngine::new(pool(4)).with_batch_policy(policy),
        ));
    }
    engines
}

#[test]
fn every_scalar_op_and_policy_matches_the_dense_oracle() {
    let ops = [MatrixOp::Identity, MatrixOp::Transpose, MatrixOp::Adjoint];
    for (name, mut engine) in engines() {
        for lhs_op in ops {
            for rhs_op in ops {
                for beta in [c64(0.0, 0.0), c64(-0.25, 0.125)] {
                    let label = format!("{name} {lhs_op:?} {rhs_op:?} beta={beta}");
                    check::<f32>(&mut engine, [lhs_op, rhs_op], beta, &label);
                    check::<f64>(&mut engine, [lhs_op, rhs_op], beta, &label);
                    check::<Complex32>(&mut engine, [lhs_op, rhs_op], beta, &label);
                    check::<Complex64>(&mut engine, [lhs_op, rhs_op], beta, &label);
                }
            }
        }
    }
}

/// `A` stored `[1..6]` read as the transpose of a column-major 3x2 matrix,
/// times `B = [10, 20, 30]`, is `[140, 320]`; the compact identity layout
/// would read `[220, 280]`. It runs as one of two disjoint, non-affine jobs
/// with nonzero offsets and nontrivial alpha/beta.
#[test]
fn nonsquare_real_transpose_reads_the_lowered_strides() {
    for (name, mut engine) in engines() {
        let lhs = [-9.0, -9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, -1.5];
        let rhs = [-9.0, 10.0, 20.0, 30.0, 2.0, 1.0];
        let jobs = [
            batch_job((2, 3, 1), (1, 1, 0)),
            batch_job((1, 2, 1), (4, 7, 3)),
        ];
        assert_eq!(strided_batch_runs(&jobs), [1, 1]);
        let mut out = [7.0, -1.0, 3.0, 11.0, -4.0, 5.0];
        let (alpha, beta) = (c64(2.0, 0.0), c64(-0.5, 0.0));
        let (result, _) = run::<f64>(
            &mut engine,
            &jobs,
            [1, 1, 1],
            &mut out,
            &lhs,
            &rhs,
            [MatrixOp::Transpose, MatrixOp::Identity],
            alpha,
            beta,
        );
        result.unwrap();
        // Job 0: [140, 320] at out[2..4]; job 1: [0.5, -1.5] . [2, 1] = -0.5 at out[5].
        let want = [
            7.0,
            -1.0,
            2.0 * 140.0 - 0.5 * 3.0,
            2.0 * 320.0 - 0.5 * 11.0,
            -4.0,
            2.0 * -0.5 - 0.5 * 5.0,
        ];
        for (found, want) in out.iter().zip(want) {
            assert!((found - want).abs() <= 1e-12, "{name}: {out:?} vs {want}");
        }
    }
}

/// A complex adjoint pair with base and job offsets and complex alpha/beta,
/// against the hand-written conjugate-transposed products.
#[test]
fn complex_adjoint_conjugates_and_transposes() {
    for (name, mut engine) in engines() {
        let a: Vec<Complex64> = (0..6)
            .map(|i| c64(1.0 + i as f64, 0.5 - i as f64))
            .collect();
        let b: Vec<Complex64> = (0..6)
            .map(|i| c64(-0.5 * i as f64, 2.0 + i as f64))
            .collect();
        let mut lhs = vec![c64(-99.0, 99.0); 3];
        lhs.extend(&a);
        lhs.extend(&a[..2]);
        let mut rhs = vec![c64(-99.0, 99.0); 2];
        rhs.extend(&b);
        rhs.extend(&b[..2]);
        // Job 0: m=2, k=3, n=2 (A stored 3x2, B stored 2x3); job 1: 1x2x1.
        let jobs = [
            batch_job((2, 3, 2), (3, 2, 1)),
            batch_job((1, 2, 1), (0, 8, 7)),
        ];
        let initial: Vec<Complex64> = (0..9).map(|i| c64(i as f64, -1.0)).collect();
        let mut out = initial.clone();
        let (alpha, beta) = (c64(0.5, -0.75), c64(0.25, 1.5));
        let (result, looked_up) = run::<Complex64>(
            &mut engine,
            &jobs,
            [1, 1, 1],
            &mut out,
            &lhs,
            &rhs,
            [MatrixOp::Adjoint, MatrixOp::Adjoint],
            alpha,
            beta,
        );
        result.unwrap();
        assert_eq!(looked_up, 2, "{name}");
        let mut want = initial.clone();
        // Job 0: (A^H)[i,p] = conj(a[p + 3 i]), (B^H)[p,j] = conj(b[j + 2 p]).
        for j in 0..2 {
            for i in 0..2 {
                let sum: Complex64 = (0..3)
                    .map(|p| a[p + 3 * i].conj() * b[j + 2 * p].conj())
                    .sum();
                let at = 1 + 3 + i + 2 * j;
                want[at] = alpha * sum + beta * initial[at];
            }
        }
        // Job 1: lhs[9..11] = a[0..2], rhs[8..10] = b[0..2] after the base offset.
        let sum = lhs[9].conj() * rhs[8].conj() + lhs[10].conj() * rhs[9].conj();
        want[1] = alpha * sum + beta * initial[1];
        for (found, want) in out.iter().zip(&want) {
            assert!(
                (found - want).norm() <= 1e-12,
                "{name}: {out:?} vs {want:?}"
            );
        }
    }
}

#[test]
fn overlapping_destinations_are_rejected_before_any_write() {
    let mut engine = CpuEngine::new(crate::Pool::builder().threads(4).build().unwrap());
    let lhs = [1.0; 16];
    let rhs = [2.0; 16];
    // Destinations 0..4 and 3..6 overlap; job 2 is disjoint.
    let jobs = [
        batch_job((2, 2, 2), (0, 0, 0)),
        batch_job((3, 1, 1), (8, 4, 4)),
        batch_job((1, 3, 3), (3, 6, 6)),
    ];
    let mut out = [-5.0; 12];
    let (result, looked_up) = run::<f64>(
        &mut engine,
        &jobs,
        [0; 3],
        &mut out,
        &lhs,
        &rhs,
        [MatrixOp::Transpose, MatrixOp::Identity],
        c64(1.0, 0.0),
        c64(0.0, 0.0),
    );
    let error = result.unwrap_err();
    assert!(
        matches!(&error, DenseError::Backend { op: "grouped_gemm", message, .. } if message.contains("jobs 0 and 2 overlap")),
        "{error:?}"
    );
    assert_eq!(looked_up, 0, "rejected before any plan");
    assert_eq!(out, [-5.0; 12]);
}

#[test]
fn the_lowest_indexed_out_of_range_job_is_reported() {
    let mut engine = CpuEngine::new(crate::Pool::builder().threads(4).build().unwrap());
    let lhs = [1.0; 8];
    let rhs = [2.0; 8];
    // Jobs 1 and 3 read past their buffers; job 3's rhs fails, job 1's lhs.
    let jobs = [
        batch_job((1, 2, 1), (0, 0, 0)),
        batch_job((2, 4, 1), (1, 2, 0)),
        batch_job((1, 1, 1), (3, 0, 0)),
        batch_job((1, 2, 2), (4, 0, 6)),
    ];
    let mut out = [-5.0; 8];
    let (result, _) = run::<f64>(
        &mut engine,
        &jobs,
        [0; 3],
        &mut out,
        &lhs,
        &rhs,
        [MatrixOp::Adjoint, MatrixOp::Identity],
        c64(1.0, 0.0),
        c64(0.0, 0.0),
    );
    let error = result.unwrap_err();
    assert!(
        matches!(&error, DenseError::Backend { op: "grouped_gemm", message, .. } if message.starts_with("job 1 lhs")),
        "{error:?}"
    );
    assert_eq!(out, [-5.0; 8]);
}

#[path = "../../tests/support/warm_lanes.rs"]
mod warm_lanes;

/// Purpose: the premise of the warm multi-lane allocation test
/// (`tests/warm_lane_allocations.rs`, which cannot see the placement): under
/// `Outer` its heterogeneous jobs, each estimated above zero, run on one lane
/// per job up to the pool's width, not on one.
#[test]
fn the_warm_allocation_fixture_runs_on_four_lanes() {
    let jobs = warm_lanes::jobs();
    let pool = crate::Pool::builder()
        .threads(warm_lanes::THREADS)
        .build()
        .unwrap();
    let mut engine = CpuEngine::new(pool).with_batch_policy(BatchPolicy::new(BatchStrategy::Outer));
    let (lhs, rhs) = ([1.0; warm_lanes::LEN], [2.0; warm_lanes::LEN]);
    let mut out = [0.0; warm_lanes::LEN];
    let recording = crate::probe::record();
    let (result, _) = run::<f64>(
        &mut engine,
        &jobs,
        [0; 3],
        &mut out,
        &lhs,
        &rhs,
        [MatrixOp::Identity; 2],
        c64(1.0, 0.0),
        c64(0.0, 0.0),
    );
    result.unwrap();
    assert_eq!(
        recording.get(crate::probe::Event::BlockLanes),
        jobs.len().min(warm_lanes::THREADS)
    );
}

/// Purpose: zero-depth jobs of a grouped batch, which estimate no work and
/// run on whatever lane is free first, still scale their destinations:
/// `(1,0,1)`, `(2,0,1)`, `(3,0,1)` with `beta = -2` leave `-2 D` in every
/// destination element and touch nothing else.
#[test]
fn zero_depth_jobs_scale_their_destinations() {
    let jobs = [
        batch_job((1, 0, 1), (0, 0, 0)),
        batch_job((2, 0, 1), (2, 0, 0)),
        batch_job((3, 0, 1), (5, 0, 0)),
    ];
    let initial: Vec<f64> = (1..=9).map(f64::from).collect();
    for (name, mut engine) in engines() {
        let mut out = initial.clone();
        let (result, _) = run::<f64>(
            &mut engine,
            &jobs,
            [0; 3],
            &mut out,
            &[0.0],
            &[0.0],
            [MatrixOp::Identity; 2],
            c64(0.75, 0.0),
            c64(-2.0, 0.0),
        );
        result.unwrap();
        assert_eq!(
            out,
            [-2.0, 2.0, -6.0, -8.0, 5.0, -12.0, -14.0, -16.0, 9.0],
            "{name}"
        );
    }
}

mod plan_cache {
    use super::*;
    use crate::block_kernel::gemm::{
        cached_plan, GemmPlanCache, GemmPlanKey, Geometry, MemberAxis, ENTRY_OVERHEAD_BYTES,
    };
    use std::sync::Arc;
    use symtn_core::{ErasedStructureCacheControl, StructureCache, StructureCacheKind};
    use tcontract::api::Scalar as PlanScalar;
    use tcontract::{Algorithm, Plan, SliceAccumulationSource};

    fn cache(budget: u64) -> GemmPlanCache {
        StructureCache::new(StructureCacheKind::GemmPlans, budget)
    }

    fn geometry(mkn: (usize, usize, usize), ops: [MatrixOp; 2]) -> Geometry {
        Geometry::new(&batch_job(mkn, (0, 0, 0)), ops).unwrap()
    }

    /// `plan` run serially on fixed inputs with nontrivial alpha and beta,
    /// widened bit for bit.
    fn execute<T: Scalar + PlanScalar + Default>(plan: &Plan<T>, at: &Geometry) -> Vec<[u64; 2]> {
        let [m, k, n] = at.mkn;
        let data = |len: usize, salt: f64| (0..len).map(|i| T::make(value(i, salt))).collect();
        let (lhs, rhs): (Vec<T>, Vec<T>) = (data(m * k, 0.5), data(k * n, 7.0));
        let mut out: Vec<T> = data(m * n, 3.0);
        plan.execute_slices_accum(
            &mut tcontract_exec::Exec::serial(),
            T::make(c64(0.75, -0.5)),
            (&lhs, 0),
            (&rhs, 0),
            T::make(c64(-0.25, 0.125)),
            SliceAccumulationSource::Output,
            (&mut out, 0),
        )
        .unwrap();
        out.iter()
            .map(|x| [x.wide().re.to_bits(), x.wide().im.to_bits()])
            .collect()
    }

    fn builds<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let recording = crate::probe::record();
        let result = f();
        (result, recording.get(crate::probe::Event::GemmPlanBuild))
    }

    /// Small Faer geometries in every op lowering, and a `Complex64` one
    /// above tcontract's default Faer volume limit, which plans Packed.
    fn cases() -> Vec<Geometry> {
        let ops = [MatrixOp::Identity, MatrixOp::Transpose, MatrixOp::Adjoint];
        let mut cases = Vec::new();
        for a in ops {
            for b in ops {
                cases.push(geometry((3, 4, 2), [a, b]));
                cases.push(geometry((64, 64, 64), [a, b]));
            }
        }
        cases
    }

    fn hit_equals_rebuild<T: Scalar + PlanScalar + Default>() {
        let cache = cache(1 << 26);
        for at in cases() {
            let cold = cached_plan::<T>(&cache, at, MemberAxis::ONE).unwrap();
            let (hit, built) = builds(|| cached_plan::<T>(&cache, at, MemberAxis::ONE).unwrap());
            assert_eq!(built, 0, "{at:?}: a repeat is a hit");
            assert!(Arc::ptr_eq(&cold, &hit), "{at:?}");
            let rebuilt = at.plan::<T>(MemberAxis::ONE).unwrap();
            assert_eq!(hit.report().algorithm, rebuilt.report().algorithm);
            assert_eq!(execute(&hit, &at), execute(&rebuilt, &at), "{at:?}");
        }
    }

    #[test]
    fn a_cached_plan_computes_what_a_rebuilt_plan_computes_bit_for_bit() {
        hit_equals_rebuild::<f32>();
        hit_equals_rebuild::<f64>();
        hit_equals_rebuild::<Complex32>();
        hit_equals_rebuild::<Complex64>();
    }

    #[test]
    fn every_reachable_strategy_is_covered_by_the_cases() {
        // What: the lowered GEMM always has nonempty m, n and k roles, so
        // tcontract never plans it Elementwise (all-batch); small geometries
        // plan Faer, and `Complex64` above the Faer volume limit Packed unless
        // the engine is serial.
        let algorithm = |at: Geometry| {
            at.plan::<Complex64>(MemberAxis::ONE)
                .unwrap()
                .report()
                .algorithm
        };
        for at in cases() {
            let want = if at.mkn == [64, 64, 64] {
                Algorithm::Packed
            } else {
                Algorithm::Faer
            };
            assert_eq!(algorithm(at), want, "{at:?}");
            let serial = algorithm(at.on_serial_engine(true));
            assert_eq!(serial, Algorithm::Faer, "{at:?} on a serial engine");
            assert_eq!(
                at.plan::<f64>(MemberAxis::ONE).unwrap().report().algorithm,
                Algorithm::Faer
            );
        }
        for mkn in [(1, 1, 1), (3, 0, 2), (0, 3, 2), (0, 0, 0)] {
            let at = geometry(mkn, [MatrixOp::Identity; 2]);
            assert_ne!(algorithm(at), Algorithm::Elementwise, "{mkn:?}");
        }
    }

    #[test]
    fn every_key_field_separates_entries() {
        let cache = cache(1 << 24);
        let base = geometry((3, 4, 2), [MatrixOp::Identity; 2]);
        let first = cached_plan::<f64>(&cache, base, MemberAxis::ONE).unwrap();
        let mut padded_d = base;
        padded_d.strides[2] = [1, 4];
        let variants = [
            ("m", geometry((4, 4, 2), [MatrixOp::Identity; 2])),
            ("k", geometry((3, 5, 2), [MatrixOp::Identity; 2])),
            ("n", geometry((3, 4, 3), [MatrixOp::Identity; 2])),
            (
                "A strides",
                geometry((3, 4, 2), [MatrixOp::Transpose, MatrixOp::Identity]),
            ),
            (
                "B strides",
                geometry((3, 4, 2), [MatrixOp::Identity, MatrixOp::Transpose]),
            ),
            ("D strides", padded_d),
        ];
        let charged = std::cell::Cell::new(cache.info().charged_bytes());
        let misses = std::cell::Cell::new(1);
        let check = |what: &str, lookup: &dyn Fn() -> bool| {
            // What: the changed field misses (a new plan is built), and the
            // next lookup of it hits.
            let (fresh, built) = builds(lookup);
            assert!(fresh, "{what}: a distinct entry");
            assert_eq!(built, 1, "{what}: built once");
            assert_eq!(builds(lookup).1, 0, "{what}: then hit");
            misses.set(misses.get() + 1);
            let info = cache.info();
            assert_eq!(info.misses(), misses.get(), "{what}");
            assert!(info.charged_bytes() > charged.get(), "{what}: charged");
            charged.set(info.charged_bytes());
        };
        for (what, at) in variants {
            check(what, &|| {
                !Arc::ptr_eq(
                    &cached_plan::<f64>(&cache, at, MemberAxis::ONE).unwrap(),
                    &first,
                )
            });
        }
        for (what, members, strides) in [
            ("members", 2, [6, 12, 8]),
            ("member count", 3, [6, 12, 8]),
            ("D step", 2, [7, 12, 8]),
            ("A step", 2, [6, 13, 8]),
            ("B step", 2, [6, 12, 9]),
        ] {
            let axis = MemberAxis::new(members, strides).unwrap();
            check(what, &|| cached_plan::<f64>(&cache, base, axis).is_ok());
        }
        check("dtype", &|| {
            cached_plan::<f32>(&cache, base, MemberAxis::ONE).is_ok()
        });
        // Adjoint and Transpose lower to the same strides; only the
        // conjugation flag tells the plans apart.
        let transposed = geometry((3, 4, 2), [MatrixOp::Transpose, MatrixOp::Transpose]);
        let plain = cached_plan::<Complex64>(&cache, transposed, MemberAxis::ONE).unwrap();
        misses.set(misses.get() + 1);
        charged.set(cache.info().charged_bytes());
        for (what, ops) in [
            ("A conj", [MatrixOp::Adjoint, MatrixOp::Transpose]),
            ("B conj", [MatrixOp::Transpose, MatrixOp::Adjoint]),
        ] {
            let at = geometry((3, 4, 2), ops);
            assert_eq!(at.strides, transposed.strides, "{what}: premise");
            check(what, &|| {
                !Arc::ptr_eq(
                    &cached_plan::<Complex64>(&cache, at, MemberAxis::ONE).unwrap(),
                    &plain,
                )
            });
        }
        let info = cache.info();
        assert_eq!(
            (info.entries() as u64, info.admissions()),
            (misses.get(), misses.get())
        );
    }

    #[test]
    fn a_disabled_or_rejecting_cache_builds_every_lookup_with_the_same_result() {
        let at = geometry((64, 64, 64), [MatrixOp::Adjoint, MatrixOp::Identity]);
        let resident = cached_plan::<Complex64>(&cache(1 << 26), at, MemberAxis::ONE).unwrap();
        let want = execute(&resident, &at);
        // Budget 0 admits nothing; 4 KiB admits at most 2 KiB, below one
        // plan's charge.
        for budget in [0, 4096] {
            let cache = cache(budget);
            for lookup in 1..=2 {
                let (plan, built) =
                    builds(|| cached_plan::<Complex64>(&cache, at, MemberAxis::ONE).unwrap());
                assert_eq!(built, 1, "budget {budget}: lookup {lookup} builds");
                assert_eq!(execute(&plan, &at), want, "budget {budget}");
            }
            let info = cache.info();
            assert_eq!(
                (
                    info.entries(),
                    info.misses(),
                    info.rejections(),
                    info.hits()
                ),
                (0, 2, 2, 0),
                "budget {budget}"
            );
        }
    }

    #[test]
    fn concurrent_first_lookups_of_one_geometry_build_once() {
        const THREADS: usize = 8;
        let cache = cache(1 << 26);
        let at = geometry((64, 64, 64), [MatrixOp::Identity; 2]);
        let start = std::sync::Barrier::new(THREADS);
        let results: Vec<(Arc<Plan<Complex64>>, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        builds(|| cached_plan::<Complex64>(&cache, at, MemberAxis::ONE).unwrap())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // What: one thread built, every thread got its plan, and the waiters
        // count as hits rather than duplicate builds.
        assert_eq!(results.iter().map(|(_, built)| built).sum::<usize>(), 1);
        assert!(results
            .iter()
            .all(|(plan, _)| Arc::ptr_eq(plan, &results[0].0)));
        let info = cache.info();
        assert_eq!(
            (info.misses(), info.hits(), info.duplicate_builds()),
            (1, THREADS as u64 - 1, 0)
        );
    }

    #[test]
    fn a_cleared_cache_rebuilds_the_same_plan() {
        let cache = cache(1 << 26);
        let at = geometry((5, 3, 4), [MatrixOp::Adjoint, MatrixOp::Transpose]);
        let before = cached_plan::<Complex32>(&cache, at, MemberAxis::ONE).unwrap();
        ErasedStructureCacheControl::clear(&cache);
        let info = cache.info();
        assert_eq!(
            (info.entries(), info.charged_bytes(), info.misses()),
            (0, 0, 0)
        );
        let (after, built) =
            builds(|| cached_plan::<Complex32>(&cache, at, MemberAxis::ONE).unwrap());
        // What: the clear dropped the entry (a held plan stays valid), and
        // the rebuild computes the same values.
        assert_eq!(built, 1);
        assert!(!Arc::ptr_eq(&before, &after));
        assert_eq!(execute(&before, &at), execute(&after, &at));
        assert_eq!(cache.info().entries(), 1);
    }

    #[test]
    fn an_entry_is_charged_its_plans_retained_bytes_plus_the_fixed_overhead() {
        // What: the cache statistic is the plan's own footprint, as tcontract
        // counts it, plus the key and entry overhead, for every strategy a
        // block GEMM plans.
        let fixed = (std::mem::size_of::<GemmPlanKey>() + ENTRY_OVERHEAD_BYTES) as u64;
        for (mkn, want) in [
            ((3, 4, 2), Algorithm::Faer),
            ((1, 4, 1), Algorithm::InnerProduct),
            ((64, 64, 64), Algorithm::Packed),
        ] {
            let cache = cache(1 << 26);
            let at = geometry(mkn, [MatrixOp::Adjoint, MatrixOp::Identity]);
            let plan = cached_plan::<Complex64>(&cache, at, MemberAxis::ONE).unwrap();
            assert_eq!(plan.report().algorithm, want, "{mkn:?}: premise");
            assert_eq!(
                cache.info().charged_bytes(),
                plan.retained_bytes() as u64 + fixed,
                "{mkn:?}"
            );
        }
    }
}

/// Purpose: the lane model's GEMM width is tcontract's own answer for the
/// plan and the share, with the whole share reserved where the plan's route
/// decides none (an inner product, a zero alpha).
#[test]
fn a_gemm_grant_is_the_plans_execution_width() {
    use crate::block_kernel::gemm::{grant, Geometry, MemberAxis};
    use tcontract::api::Scalar as PlanScalar;
    use tcontract::{OutputContract, Plan};

    fn check<T: PlanScalar + Default>(
        exec: &tcontract_exec::Exec<'_>,
        mkn: (usize, usize, usize),
        alpha: T,
    ) -> Vec<Option<usize>> {
        let at = Geometry::new(&batch_job(mkn, (0, 0, 0)), [MatrixOp::Identity; 2]).unwrap();
        let plan: Plan<T> = at.plan(MemberAxis::ONE).unwrap();
        let mut seen = Vec::new();
        for output in [OutputContract::Initialized, OutputContract::Fresh] {
            for budget in 1..=exec.budget() {
                let want = plan.execution_width(exec, budget, alpha, output).unwrap();
                let got = grant(&plan, exec, budget, alpha, output);
                assert_eq!(got, want.map_or(budget, |w| w.get()), "{mkn:?} {budget}");
                seen.push(want.map(|w| w.get()));
            }
        }
        seen
    }

    let row = WidthCosts::flat(std::time::Duration::from_nanos(1));
    let pool = crate::Pool::builder()
        .threads(8)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    CpuEngine::new(pool)
        .with_contraction_exec(|exec, _, _| {
            let one = c64(1.0, 0.0);
            let faer = check::<f64>(exec, (256, 256, 256), 1.0);
            let packed = check::<Complex64>(exec, (64, 64, 64), one);
            assert!(faer.iter().chain(&packed).all(Option::is_some), "premise");
            assert!(
                packed.iter().any(|w| *w > Some(1)),
                "premise: a widened plan"
            );
            check::<f64>(exec, (3, 4, 2), 1.0);
            let dot = check::<Complex64>(exec, (1, 4, 1), one);
            let zero = check::<Complex64>(exec, (64, 64, 64), c64(0.0, 0.0));
            assert!(dot.iter().chain(&zero).all(Option::is_none), "premise");
            Ok(())
        })
        .unwrap();
}
