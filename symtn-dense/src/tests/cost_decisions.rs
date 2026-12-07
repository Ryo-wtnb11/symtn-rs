//! Every width and time decision of the block lanes on a fixed fixture set,
//! as `probe::decisions` logs it at each decision exit: the block
//! placement (`driver::place`), the one-block share (`driver::on_lanes`)
//! and the gauge sweep width (`Sweep::width`).
//!
//! Purpose: a change to the cost plumbing that claims to keep every
//! decision proves it here. The decisions whose inputs do not depend on
//! the host (pinned dispatch rows and work models, tlinalg's work formulas)
//! are compared with the committed `cost_decisions.golden`; this is a
//! regression record, not a correctness oracle, so it is the one recorded
//! output this crate compares against. Rewrite it with
//! `SYMTN_BLESS_DECISIONS=1` only in a change that means to alter a
//! decision. The decisions that read host-detected rates (tcontract's
//! `ns_per_flop`, its plans' widths) are logged by the ignored
//! `host_decisions` instead, which a change compares between its base and
//! head on one host.
//!
//! Dispatch rows are injected through the pool builder
//! (`Pool::builder().dispatch_costs(..)`, no multi-node term), so a token
//! prices every width from the row given here whatever the host.

use std::num::NonZeroUsize;
use std::time::Duration;

use tcontract_exec::{BatchPolicy, BatchStrategy, Exec, WorkModel};
use tenferro_cpu::threadteam::{DispatchCosts, HostClass, WidthCosts};
use tenferro_cpu::{CpuEngine, Pool};

use super::*;
use crate::block_kernel::driver::{self, BlockOp, Entry, LaneMembers, OpKind};
use crate::block_kernel::factor::{self, Eigh, Qr, Svd};
use crate::cost::Grant;
use crate::factor_gauge::{GaugeScalar, Sweep};
use crate::lanes::{GrantKey, LaneTables};

const BUDGETS: [usize; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 48, 64];

/// The dispatch rows every fixture runs on: a flat row and two class rows.
fn rows() -> [(&'static str, DispatchCosts); 3] {
    let flat = WidthCosts::flat(Duration::from_nanos(1000));
    [
        ("flat-1us", DispatchCosts::new(flat, flat, flat)),
        (
            "x86_64-avx512",
            DispatchCosts::for_class(HostClass::X86_64Avx512),
        ),
        (
            "aarch64-apple",
            DispatchCosts::for_class(HostClass::Aarch64Apple),
        ),
    ]
}

/// One multiply-add per ns and no overheads, so a time is its work.
fn model() -> WorkModel {
    WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0)
        .with_min_work_per_lane_ns(0.0)
        .with_min_items(2)
        .with_min_items_per_lane(1)
}

fn engine(threads: usize, row: DispatchCosts, strategy: BatchStrategy) -> CpuEngine {
    let pool = Pool::builder()
        .threads(threads)
        .dispatch_costs(row)
        .build()
        .unwrap();
    CpuEngine::new(pool).with_batch_policy(BatchPolicy::new(strategy).with_model(model()))
}

/// Runs `f` on an engine of every row, budget and strategy, each run's
/// decisions headed by its configuration.
fn sweep(log: &mut Vec<String>, name: &str, f: impl FnMut(&mut CpuEngine)) {
    sweep_in(log, name, &[BatchStrategy::Auto, BatchStrategy::Outer], f);
}

fn sweep_in(
    log: &mut Vec<String>,
    name: &str,
    strategies: &[BatchStrategy],
    mut f: impl FnMut(&mut CpuEngine),
) {
    for (row_name, row) in rows() {
        for budget in BUDGETS {
            for &strategy in strategies {
                let mut engine = engine(budget, row, strategy);
                let ((), lines) = crate::probe::decisions(|| f(&mut engine));
                log.push(format!(
                    "# {name} row={row_name} budget={budget} {strategy:?}"
                ));
                log.extend(lines);
            }
        }
    }
}

/// Blocks of a given work (ns under [`model`]) under tlinalg's
/// factorization width rule, run as no-ops.
struct Synthetic;

impl BlockOp for Synthetic {
    type Job = f64;
    type Lane = ();
    const ENTRY: Entry = Entry::Linalg;
    const KIND: OpKind = OpKind::Factorization;
    const LABEL: &'static str = "synthetic";

    fn work(&self, _: usize, job: &f64) -> f64 {
        *job
    }

    fn grant(&self, _: usize, job: &f64, exec: &Exec<'_>, budget: usize, _: Duration) -> Grant {
        crate::cost::single(factor::grant(exec, budget, [*job; 2]))
    }

    fn grant_row(
        &self,
        _: usize,
        job: &f64,
        exec: &Exec<'_>,
        _: Duration,
        row: &mut [Grant],
        scratch: &mut Vec<NonZeroUsize>,
    ) {
        row.fill(crate::cost::single(1));
        factor::grant_row(exec, [*job; 2], row, scratch);
    }

    fn grant_key(&self, _: usize, job: &f64) -> GrantKey {
        [job.to_bits(), 0, 0, 0]
    }

    fn lane(&self, _: &mut LaneMembers<'_, f64>, _: &Exec<'_>) {}

    fn run(&self, _: usize, _: &mut f64, (): &mut (), _: Exec<'_>) -> Result<(), DenseError> {
        Ok(())
    }
}

/// Block works (ns): many small blocks (U(1)-like), a few skewed ones
/// (SU(2)-like), one dominant block, equal blocks, tiny blocks, one block.
fn synthetic_batches() -> [(&'static str, Vec<f64>); 6] {
    [
        (
            "many-small",
            (0..32).map(|i| 2000.0 + 500.0 * (i % 7) as f64).collect(),
        ),
        (
            "few-skewed",
            vec![400_000.0, 90_000.0, 20_000.0, 5_000.0, 1_000.0],
        ),
        ("one-dominant", {
            let mut works = vec![3000.0; 8];
            works[3] = 2_000_000.0;
            works
        }),
        ("all-equal", vec![50_000.0; 12]),
        ("tiny", vec![100.0; 4]),
        ("one", vec![200_000.0]),
    ]
}

fn value(i: usize, salt: f64) -> Complex64 {
    let x = i as f64 + salt;
    Complex64::new((0.37 * x).sin(), (0.11 * x).cos())
}

/// A scalar the fixtures factor and solve in.
trait Element: Copy + Default {
    fn make(value: Complex64) -> Self;
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_>;
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
}

impl Element for f64 {
    fn make(value: Complex64) -> Self {
        value.re
    }
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
        DenseRead::F64(view)
    }
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
        DenseWrite::F64(view)
    }
}

impl Element for Complex64 {
    fn make(value: Complex64) -> Self {
        value
    }
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
        DenseRead::C64(view)
    }
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
        DenseWrite::C64(view)
    }
}

/// Column-major `m x n` matrices of every shape.
fn matrices<T: Element>(shapes: &[[usize; 2]]) -> Vec<Vec<T>> {
    shapes
        .iter()
        .enumerate()
        .map(|(b, [m, n])| (0..m * n).map(|i| T::make(value(i, b as f64))).collect())
        .collect()
}

/// Matrix shapes: many small blocks (U(1)-like) and a few skewed ones
/// (SU(2)-like).
const SHAPES: [(&str, &[[usize; 2]]); 2] = [
    (
        "many-small",
        &[
            [4, 4],
            [6, 3],
            [5, 5],
            [8, 4],
            [3, 3],
            [6, 6],
            [4, 7],
            [5, 2],
        ],
    ),
    ("few-skewed", &[[48, 48], [24, 16], [8, 8]]),
];

fn reads<'a, T: Element>(
    data: &'a [Vec<T>],
    shapes: &'a [[usize; 2]],
    strides: &'a [[usize; 2]],
) -> Vec<DenseRead<'a>> {
    data.iter()
        .zip(shapes.iter().zip(strides))
        .map(|(data, (shape, strides))| T::read(DenseView::new(data, shape, strides, 0).unwrap()))
        .collect()
}

fn col_major(shapes: &[[usize; 2]]) -> Vec<[usize; 2]> {
    shapes.iter().map(|&[m, _]| [1, m]).collect()
}

/// Owned factorization `F` of `inputs`, outcomes dropped.
fn factorize<F: factor::Factor>(engine: &mut CpuEngine, inputs: &[DenseRead<'_>]) {
    factor::factorize_batch::<F>(engine, inputs, &mut |_, _| Ok(())).unwrap();
}

/// Square systems `A X = B` of orders `n` and `k` right-hand sides.
fn solve<T: Element>(engine: &mut CpuEngine, orders: &[[usize; 2]]) {
    let a_shapes: Vec<[usize; 2]> = orders.iter().map(|&[n, _]| [n, n]).collect();
    let b_shapes: Vec<[usize; 2]> = orders.iter().map(|&[n, k]| [n, k]).collect();
    let a_data = matrices::<T>(&a_shapes);
    let b_data = matrices::<T>(&b_shapes);
    let mut x_data: Vec<Vec<T>> = b_data.iter().map(|b| vec![T::default(); b.len()]).collect();
    let (a_strides, b_strides) = (col_major(&a_shapes), col_major(&b_shapes));
    let a = reads(&a_data, &a_shapes, &a_strides);
    let b = reads(&b_data, &b_shapes, &b_strides);
    let mut x: Vec<DenseWrite<'_>> = x_data
        .iter_mut()
        .zip(b_shapes.iter().zip(&b_strides))
        .map(|(x, (shape, strides))| T::write(DenseViewMut::new(x, shape, strides, 0).unwrap()))
        .collect();
    let _ = crate::block_kernel::solve::solve_batch_into(
        &mut DefaultDenseExecutor::new(),
        engine,
        &a,
        &b,
        &mut x,
    );
}

/// The gauge sweep width of `entries` scaled entries of `T` on the whole
/// token.
fn gauge<T: GaugeScalar>(engine: &mut CpuEngine) {
    engine
        .with_linalg_pool(|exec, _| {
            for entries in [0, 1, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000] {
                Sweep::Team(exec).width::<T>(entries);
            }
            Ok(())
        })
        .unwrap();
}

/// The decisions whose every input is pinned.
fn pinned_decisions() -> Vec<String> {
    let mut log = Vec::new();
    for (name, works) in synthetic_batches() {
        sweep(&mut log, &format!("synthetic {name}"), |engine| {
            let mut jobs = works.clone();
            driver::drive(engine, &Synthetic, &mut jobs, &mut LaneTables::default()).unwrap();
        });
    }
    for (name, shapes) in SHAPES {
        let strides = col_major(shapes);
        let real = matrices::<f64>(shapes);
        let complex = matrices::<Complex64>(shapes);
        let real = reads(&real, shapes, &strides);
        let complex = reads(&complex, shapes, &strides);
        for (scalar, inputs) in [("f64", &real), ("c64", &complex)] {
            sweep(&mut log, &format!("svd {name} {scalar}"), |engine| {
                factorize::<Svd>(engine, inputs)
            });
            sweep(&mut log, &format!("qr {name} {scalar}"), |engine| {
                factorize::<Qr>(engine, inputs)
            });
            sweep(&mut log, &format!("eigh {name} {scalar}"), |engine| {
                factorize::<Eigh>(engine, inputs)
            });
        }
    }
    let orders: &[[usize; 2]] = &[[40, 4], [24, 24], [8, 2], [6, 1], [64, 8]];
    sweep(&mut log, "solve f64", |engine| solve::<f64>(engine, orders));
    sweep(&mut log, "solve c64", |engine| {
        solve::<Complex64>(engine, orders)
    });
    // The sweep width reads no batch policy but its work model.
    let auto = &[BatchStrategy::Auto];
    sweep_in(&mut log, "gauge f32", auto, gauge::<f32>);
    sweep_in(&mut log, "gauge c64", auto, gauge::<Complex64>);
    log
}

/// Purpose: every pinned-input decision equals the recorded one.
#[test]
fn pinned_decisions_match_the_golden() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/tests/cost_decisions.golden"
    );
    let actual = pinned_decisions().join("\n") + "\n";
    if std::env::var_os("SYMTN_BLESS_DECISIONS").is_some() {
        std::fs::write(path, &actual).unwrap();
        return;
    }
    let golden = std::fs::read_to_string(path).unwrap();
    for (line, (got, want)) in actual.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "decision line {}", line + 1);
    }
    assert_eq!(actual.lines().count(), golden.lines().count());
}

/// A GEMM job's extents `(m, k, n)`.
type Mkn = (usize, usize, usize);

/// A batch of GEMM jobs of extents `(m, k, n)`, operands and destinations
/// packed one after another.
fn gemm_jobs(mkn: &[Mkn]) -> (Vec<DenseGemmBatchJob>, [usize; 3]) {
    let mut at = [0; 3];
    let jobs = mkn
        .iter()
        .map(|&(m, k, n)| {
            let job = DenseGemmBatchJob {
                dst_offset: at[0],
                lhs_offset: at[1],
                rhs_offset: at[2],
                rows: m,
                contracted: k,
                cols: n,
            };
            at = [at[0] + m * n, at[1] + m * k, at[2] + k * n];
            job
        })
        .collect();
    (jobs, at)
}

fn gemm<T: tcontract::api::Scalar + Default + Copy>(engine: &mut CpuEngine, mkn: &[Mkn], one: T) {
    let (jobs, [d, l, r]) = gemm_jobs(mkn);
    let (lhs, rhs) = (vec![one; l], vec![one; r]);
    let mut out = vec![T::default(); d];
    let dims = [d];
    let mut output = DenseViewMut::new(&mut out, &dims, &[1], 0).unwrap();
    crate::block_kernel::gemm::gemm_batch_into(
        engine,
        &mut Default::default(),
        &mut output,
        DenseView::new(&lhs, &[l], &[1], 0).unwrap(),
        DenseView::new(&rhs, &[r], &[1], 0).unwrap(),
        &jobs,
        [MatrixOp::Identity; 2],
        one,
        T::default(),
    )
    .unwrap();
}

/// LeftPolar of tall `shapes` into fresh destinations: a composite job of
/// a factorization and its products.
fn polar<T: Element>(engine: &mut CpuEngine, shapes: &[[usize; 2]]) {
    let data = matrices::<T>(shapes);
    let strides = col_major(shapes);
    let inputs = reads(&data, shapes, &strides);
    let p_shapes: Vec<[usize; 2]> = shapes.iter().map(|&[_, n]| [n, n]).collect();
    let p_strides = col_major(&p_shapes);
    let mut w: Vec<Vec<T>> = data.iter().map(|d| vec![T::default(); d.len()]).collect();
    let mut p: Vec<Vec<T>> = p_shapes
        .iter()
        .map(|[n, _]| vec![T::default(); n * n])
        .collect();
    let mut dests: Vec<FactorDest<'_>> = w
        .iter_mut()
        .zip(&mut p)
        .enumerate()
        .map(|(i, (w, p))| {
            let w = T::write(DenseViewMut::new(w, &shapes[i], &strides[i], 0).unwrap());
            let p = T::write(DenseViewMut::new(p, &p_shapes[i], &p_strides[i], 0).unwrap());
            FactorDest::new([Some(w), Some(p), None], FactorPlacement::AsComputed)
        })
        .collect();
    let _ = factor::factorize_into(
        engine,
        DenseFactorization::LeftPolar,
        &inputs,
        &mut dests,
        &mut |_, _, _| Ok(()),
    );
}

/// The decisions that read host-detected rates: GEMM batches (tcontract's
/// `ns_per_flop` and plan widths) and composite factorizations (their
/// products at the GEMM rate). Printed one per line after `@decision `
/// for `reviews/symtn-2637/decision-diff.sh`.
#[test]
#[ignore = "host-detected rates: compared between base and head on one host"]
fn host_decisions() {
    let mut log = Vec::new();
    let batches: [(&str, Vec<Mkn>); 4] = [
        (
            "many-small",
            (0..24).map(|i| (4 + i % 5, 3 + i % 4, 5 + i % 3)).collect(),
        ),
        (
            "few-skewed",
            vec![(96, 96, 96), (48, 32, 40), (16, 16, 16), (8, 4, 8)],
        ),
        ("one-dominant", {
            let mut mkn = vec![(6, 6, 6); 8];
            mkn[2] = (128, 128, 128);
            mkn
        }),
        ("all-equal", vec![(32, 32, 32); 12]),
    ];
    for (name, mkn) in &batches {
        sweep(&mut log, &format!("gemm {name} f64"), |engine| {
            gemm(engine, mkn, 1.0_f64)
        });
        sweep(&mut log, &format!("gemm {name} c64"), |engine| {
            gemm(engine, mkn, Complex64::new(1.0, 0.0))
        });
    }
    let tall: &[[usize; 2]] = &[[48, 32], [24, 16], [12, 12], [8, 3]];
    sweep(&mut log, "left-polar f64", |engine| {
        polar::<f64>(engine, tall)
    });
    sweep(&mut log, "left-polar c64", |engine| {
        polar::<Complex64>(engine, tall)
    });
    for line in log {
        println!("@decision {line}");
    }
}
