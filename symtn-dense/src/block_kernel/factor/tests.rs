use std::sync::atomic::{AtomicUsize, Ordering};

use tcontract_exec::{BatchPolicy, WorkModel};
use tenferro_cpu::Pool;

use super::*;

/// Factorization `F`'s own op with recording-only execution: cost,
/// search admission and grant are `Blocks<F>`'s, and each block records
/// the reserved width of the lane it runs on instead of factoring.
struct RecordsWidth<'a, F>(Blocks<'a, F>, Vec<AtomicUsize>);

impl<'a, F: Factor> BlockOp for RecordsWidth<'a, F> {
    type Job = Job<'a>;
    const ENTRY: Entry = Entry::Linalg;
    const KIND: OpKind = OpKind::Factorization;
    const LABEL: &'static str = F::ENTRY;
    type Lane = ();

    fn lane(&self, _: &mut LaneMembers<'_, Job<'a>>, _: &Exec<'_>) {}

    fn work(&self, index: usize, job: &Job<'a>) -> f64 {
        self.0.work(index, job)
    }

    fn modeled(&self, index: usize, job: &Job<'a>) -> bool {
        self.0.modeled(index, job)
    }

    fn grant(
        &self,
        index: usize,
        job: &Job<'a>,
        exec: &Exec<'_>,
        budget: usize,
        serial: Duration,
    ) -> Grant {
        self.0.grant(index, job, exec, budget, serial)
    }

    fn grant_row(
        &self,
        index: usize,
        job: &Job<'a>,
        exec: &Exec<'_>,
        serial: Duration,
        row: &mut [Grant],
        scratch: &mut Vec<NonZeroUsize>,
    ) {
        self.0.grant_row(index, job, exec, serial, row, scratch);
    }

    fn grant_key(&self, index: usize, job: &Job<'a>) -> GrantKey {
        self.0.grant_key(index, job)
    }

    fn run(
        &self,
        index: usize,
        _: &mut Job<'a>,
        (): &mut (),
        exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        self.1[index].store(exec.budget(), Ordering::Relaxed);
        Ok(())
    }
}

/// The reserved lane width each real input of `shapes` runs on under
/// factorization `F`, on `threads` slots of flat 100 ns dispatch at one
/// multiply-add per ns, no item overhead and a lane work minimum of
/// `lane_ns`.
fn lane_widths<F: Factor>(threads: usize, lane_ns: f64, shapes: &[&[usize]]) -> Vec<usize> {
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let row = WidthCosts::flat(Duration::from_nanos(100));
    let pool = Pool::builder()
        .threads(threads)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    let model = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0)
        .with_min_work_per_lane_ns(lane_ns);
    let mut engine =
        CpuEngine::new(pool).with_batch_policy(BatchPolicy::default().with_model(model));
    let data = vec![0.0_f64; 10000];
    // Column-major strides: each the product of the extents before it.
    let strides: Vec<Vec<usize>> = shapes
        .iter()
        .map(|shape| {
            (0..shape.len())
                .map(|axis| shape[..axis].iter().product())
                .collect()
        })
        .collect();
    let mut jobs: Vec<Job<'_>> = shapes
        .iter()
        .zip(&strides)
        .map(|(&shape, strides)| {
            let len = shape.iter().product();
            let input = DenseRead::F64(DenseView::new(&data[..len], shape, strides, 0).unwrap());
            Job {
                input,
                strides: preflight::<F>(input).unwrap(),
                outcome: None,
            }
        })
        .collect();
    let op = RecordsWidth::<F>(
        Blocks(PhantomData),
        shapes.iter().map(|_| 0.into()).collect(),
    );
    driver::drive(&mut engine, &op, &mut jobs, &mut LaneTables::default()).unwrap();
    op.1.iter().map(|w| w.load(Ordering::Relaxed)).collect()
}

/// The lanes (share, jobs) `driver::place` gives factorization `F`'s
/// owned blocks of `shapes` on `threads` slots of flat `row_ns` dispatch
/// under `model` through `cache`, and the placement's comparison sorts.
fn placed_in<F: Factor>(
    cache: &crate::lanes::LaneAllocationCache,
    threads: usize,
    row_ns: u64,
    model: WorkModel,
    shapes: &[&[usize]],
) -> (Vec<(usize, Vec<usize>)>, usize) {
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let row = WidthCosts::flat(Duration::from_nanos(row_ns));
    let pool = Pool::builder()
        .threads(threads)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    let mut engine =
        CpuEngine::new(pool).with_batch_policy(BatchPolicy::default().with_model(model));
    let data = vec![0.0_f64; 10000];
    let strides: Vec<Vec<usize>> = shapes
        .iter()
        .map(|shape| {
            (0..shape.len())
                .map(|axis| shape[..axis].iter().product())
                .collect()
        })
        .collect();
    let jobs: Vec<Job<'_>> = shapes
        .iter()
        .zip(&strides)
        .map(|(&shape, strides)| {
            let len = shape.iter().product();
            let input = DenseRead::F64(DenseView::new(&data[..len], shape, strides, 0).unwrap());
            Job {
                input,
                strides: preflight::<F>(input).unwrap(),
                outcome: None,
            }
        })
        .collect();
    engine
        .with_linalg_pool(|exec, _| {
            let mut tables = LaneTables::default();
            let recording = crate::probe::record();
            driver::place(exec, &Blocks::<F>(PhantomData), &jobs, cache, &mut tables);
            let sorts = recording.get(crate::probe::Event::PlacementSort);
            let p = tables.placement();
            let lanes = (0..p.lanes())
                .map(|l| (p.share(l), p.jobs(l).to_vec()))
                .collect();
            Ok((lanes, sorts))
        })
        .unwrap()
}

/// [`placed_in`] through a cache of its own that admits nothing.
fn placed<F: Factor>(
    threads: usize,
    row_ns: u64,
    model: WorkModel,
    shapes: &[&[usize]],
) -> (Vec<(usize, Vec<usize>)>, usize) {
    let uncached =
        crate::lanes::LaneAllocationCache::new(symtn_core::StructureCacheKind::LaneAllocations, 0);
    placed_in::<F>(&uncached, threads, row_ns, model, shapes)
}

/// Purpose: the batch decision caps the searched lane count. Four f64
/// SVDs `10 x 10` on four slots (flat 100 ns dispatch, one multiply-add
/// per ns, no overhead, a 2000 ns lane minimum, `min_items = 2`,
/// `min_items_per_lane = 1`): 4000 ns admit four slots but the decision
/// two lanes; no payback pays, so every grant is one; no equal share
/// beats the baseline and the reservation's four lanes exceed the cap.
/// The result is the baseline's two lanes of two slots, jobs `[0, 2]` and
/// `[1, 3]`.
#[test]
fn the_batch_decision_caps_the_searched_lanes() {
    let model = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0)
        .with_min_work_per_lane_ns(2000.0)
        .with_min_items(2)
        .with_min_items_per_lane(1);
    let (lanes, _) = placed::<Svd>(4, 100, model, &[&[10, 10][..]; 4]);
    assert_eq!(lanes, [(2, vec![0, 2]), (2, vec![1, 3])]);
}

/// Purpose: a one-lane placement returns before ordering its jobs, for
/// both one-lane reasons: a QR batch whose whole estimate pays
/// for no width (one slot), and an SVD batch whose every block widens but
/// whose `min_items` admits one lane. The blocks have distinct
/// estimates in permuted order, `[2 + pi(j), 1]` and `[128 + pi(j), 1]`.
#[test]
fn a_one_lane_placement_sorts_nothing() {
    let pi = [5, 1, 7, 3, 8, 2, 6, 4];
    let qr: Vec<[usize; 2]> = pi.iter().map(|&p| [2 + p, 1]).collect();
    let qr: Vec<&[usize]> = qr.iter().map(|s| &s[..]).collect();
    let unit = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0);
    let (lanes, sorts) = placed::<Qr>(2, 1_000_000_000, unit, &qr);
    assert_eq!((lanes, sorts), (vec![(1, (0..8).collect())], 0));

    let svd: Vec<[usize; 2]> = pi.iter().map(|&p| [128 + p, 1]).collect();
    let svd: Vec<&[usize]> = svd.iter().map(|s| &s[..]).collect();
    let gated = WorkModel::default()
        .with_muladds_per_ns(1e-6)
        .with_item_overhead_ns(0.0)
        .with_min_items(usize::MAX);
    let (lanes, sorts) = placed::<Svd>(2, 1, gated, &svd);
    assert_eq!((lanes, sorts), (vec![(2, (0..8).collect())], 0));
}

/// Purpose: a searched factorization batch is admitted to the
/// lane-allocation cache (here a cache of the test's own), and the
/// repeat, a hit, equals the cold search and sorts nothing: the
/// four `10 x 10` SVDs on a lane-capped model, an SVD mix (`80 x 80` and
/// three `4 x 4`) and the same mix of general eigenvalues. The first call of each misses and
/// the second hits.
#[test]
fn a_repeated_searched_batch_hits_its_cold_placement() {
    let capped = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0)
        .with_min_work_per_lane_ns(2000.0)
        .with_min_items(2)
        .with_min_items_per_lane(1);
    let unit = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0);
    let small: &[usize] = &[4, 4];
    let mix: &[&[usize]] = &[&[80, 80], small, small, small];
    type Placed = (Vec<(usize, Vec<usize>)>, usize);
    let twice = |placed: &dyn Fn(&crate::lanes::LaneAllocationCache) -> Placed| {
        let cache = crate::lanes::LaneAllocationCache::new(
            symtn_core::StructureCacheKind::LaneAllocations,
            1 << 20,
        );
        let (cold, _) = placed(&cache);
        let info = cache.info();
        assert_eq!((info.hits(), info.misses(), info.admissions()), (0, 1, 1));
        let (warm, sorts) = placed(&cache);
        assert_eq!((&warm, sorts), (&cold, 0));
        assert_eq!(cache.info().hits(), 1);
        cold
    };
    let shapes = [&[10, 10][..]; 4];
    let r3 = twice(&|cache| placed_in::<Svd>(cache, 4, 100, capped, &shapes));
    assert_eq!(r3, [(2, vec![0, 2]), (2, vec![1, 3])]);
    let svd = twice(&|cache| placed_in::<Svd>(cache, 4, 100, unit, mix));
    assert_eq!(svd, [(4, vec![0, 1, 2, 3])]);
    let eig = twice(&|cache| placed_in::<EigVals>(cache, 4, 100, unit, mix));
    assert_eq!(eig, [(4, vec![0, 1, 2, 3])]);
}

/// Purpose: each lane of a destination batch is set up once, before its
/// first block, with a workspace sufficient for every block it runs:
/// every block of a lane runs with that one setup, whose workspace is
/// never regrown, and the setup and its release happen on the thread
/// that runs the lane's solves, on uneven blocks over two forced lanes
/// and on the single-lane path, including a two-item and an empty-batch
/// input; every block succeeds, so no workspace was short.
#[test]
fn each_lane_is_set_up_once_for_all_its_blocks() {
    use crate::factor_dest::validate;
    use std::collections::BTreeMap;
    use tcontract_exec::BatchStrategy;
    let shapes: [&[usize]; 5] = [&[40, 30], &[3, 2], &[17, 9], &[6, 5, 2], &[4, 3, 0]];
    let data = vec![0.25_f64; 2400];
    let strides: Vec<Vec<usize>> = shapes
        .iter()
        .map(|shape| {
            (0..shape.len())
                .map(|axis| shape[..axis].iter().product())
                .collect()
        })
        .collect();
    let inputs: Vec<DenseRead<'_>> = shapes
        .iter()
        .zip(&strides)
        .map(|(&shape, strides)| {
            let len = shape.iter().product();
            DenseRead::F64(DenseView::new(&data[..len], shape, strides, 0).unwrap())
        })
        .collect();
    let engines = [
        CpuEngine::serial(),
        CpuEngine::new(Pool::builder().threads(4).build().unwrap()).with_batch_policy(
            BatchPolicy::new(BatchStrategy::Split {
                lanes: std::num::NonZeroUsize::new(2).unwrap(),
            }),
        ),
    ];
    for (mut engine, lanes) in engines.into_iter().zip([1, 2]) {
        let geometry: Vec<_> = shapes
            .iter()
            .map(|shape| {
                let (m, n) = (shape[0], shape[1]);
                let k = m.min(n);
                let batch = &shape[2..];
                let q = [&[m, k][..], batch].concat();
                let r = [&[k, n][..], batch].concat();
                let q_strides: Vec<usize> = (0..q.len()).map(|a| q[..a].iter().product()).collect();
                let r_strides: Vec<usize> = (0..r.len()).map(|a| r[..a].iter().product()).collect();
                (q, q_strides, r, r_strides)
            })
            .collect();
        let mut storage: Vec<(Vec<f64>, Vec<f64>)> = geometry
            .iter()
            .map(|(q, _, r, _)| (vec![0.0; q.iter().product()], vec![0.0; r.iter().product()]))
            .collect();
        let mut dests: Vec<FactorDest<'_>> = storage
            .iter_mut()
            .zip(&geometry)
            .map(|((q, r), (qs, qst, rs, rst))| {
                FactorDest::new(
                    [
                        Some(DenseWrite::F64(
                            crate::DenseViewMut::new(q, qs, qst, 0).unwrap(),
                        )),
                        Some(DenseWrite::F64(
                            crate::DenseViewMut::new(r, rs, rst, 0).unwrap(),
                        )),
                        None,
                    ],
                    FactorPlacement::AsComputed,
                )
            })
            .collect();
        validate(crate::DenseFactorization::Qr, &inputs, &dests).unwrap();
        let mut jobs: Vec<IntoJob<'_, '_, '_>> = inputs
            .iter()
            .zip(dests.iter_mut())
            .map(|(&input, dest)| IntoJob {
                input,
                strides: preflight::<Qr>(input).unwrap(),
                dest,
                plans: [None, None],
                sizing: None,
                gauge: None,
                outcome: None,
                lane_seen: None,
            })
            .collect();
        driver::drive(
            &mut engine,
            &IntoBlocks::<Qr>(PhantomData),
            &mut jobs,
            &mut LaneTables::default(),
        )
        .unwrap();
        let mut setups = BTreeMap::new();
        for job in &jobs {
            assert_eq!(job.outcome, Some(Ok(())));
            let (id, len, setup, solve) = job.lane_seen.unwrap();
            assert_eq!(setup, solve, "set up on the thread of its solves");
            assert_eq!(
                *setups.entry(id).or_insert((len, setup)),
                (len, setup),
                "one buffer per setup"
            );
        }
        assert_eq!(setups.len(), lanes, "{lanes} lane(s)");
        for (&id, &(_, setup)) in &setups {
            assert_eq!(owners::releases_of(id), [setup], "freed once, there");
        }
    }
}

/// Purpose: a factorization batch whose every input is one matrix joins
/// the lane search with tlinalg's own width for one SVD item, while a
/// batch holding an input whose batch product is not one (including
/// zero) keeps the baseline placement. Four slots, flat 100 ns dispatch (a width pays
/// from 300 ns), one multiply-add per ns:
/// - `80 x 80` and three `4 x 4`: the large SVD's payback work is
///   `80^3 * 6e-4 = 307.2` ns, so it is granted every width; one
///   four-slot lane scores `512000 / 4 + 100 + 3 * 64 = 128292` ns
///   against the baseline's 512000 ns on four one-slot lanes;
/// - `79 x 79` instead: payback `79^3 * 6e-4 = 295.8` ns pays at no width
///   (its whole time, 493039 ns, would), so every grant is one, no
///   candidate scores below the baseline's 493039 ns, and the tie keeps
///   the baseline;
/// - the first batch with one `4 x 4 x 2` input keeps the baseline.
///
/// On six slots with a 10000 ns lane minimum, one `10000 x 1` and 120
/// `100 x 1` (payback 6 and 0.06 ns: serial at every width) give `L0 = 2`
/// lanes; the baseline and two equal lanes score 11000 ns, the
/// reservation's six one-slot lanes 10000 ns but hold more than `L0`
/// lanes and are discarded, so the baseline's two three-slot lanes run
/// every block.
#[test]
fn single_matrix_factorizations_join_the_lane_search() {
    let small: &[usize] = &[4, 4];
    assert_eq!(
        lane_widths::<Svd>(4, 0.0, &[&[80, 80], small, small, small]),
        [4; 4]
    );
    assert_eq!(
        lane_widths::<Svd>(4, 0.0, &[&[79, 79], small, small, small]),
        [1; 4]
    );
    assert_eq!(
        lane_widths::<Svd>(4, 0.0, &[&[80, 80], small, small, &[4, 4, 2]]),
        [1; 4]
    );
    let mut many: Vec<&[usize]> = vec![&[10000, 1]];
    many.extend([&[100, 1][..]; 120]);
    assert_eq!(lane_widths::<Svd>(6, 10000.0, &many), [3; 121]);
    // General eigenvalues: their whole estimate is their payback, so the
    // large block is granted every width and one four-slot lane wins as
    // for the SVD.
    assert_eq!(
        lane_widths::<EigVals>(4, 0.0, &[&[80, 80], small, small, small]),
        [4; 4]
    );
}

/// Four slots of flat 100 ns dispatch at one multiply-add per ns and no
/// item overhead (a stage pays from 300 ns).
fn flat_engine(threads: usize) -> CpuEngine {
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let row = WidthCosts::flat(Duration::from_nanos(100));
    let pool = Pool::builder()
        .threads(threads)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    let model = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0);
    CpuEngine::new(pool).with_batch_policy(BatchPolicy::default().with_model(model))
}

/// Destination jobs of `F` on `inputs`, their plans resolved as the
/// batch resolves them.
fn into_jobs<'a, 'd, 'w, F: FactorInto>(
    inputs: &[DenseRead<'a>],
    dests: &'d mut [FactorDest<'w>],
) -> Vec<IntoJob<'a, 'd, 'w>> {
    let mut jobs: Vec<_> = inputs
        .iter()
        .zip(dests)
        .map(|(&input, dest)| IntoJob {
            input,
            strides: preflight::<F>(input).unwrap(),
            dest,
            plans: [None, None],
            sizing: None,
            gauge: None,
            outcome: None,
            lane_seen: None,
        })
        .collect();
    resolve_plans::<F>(&mut jobs, false);
    jobs
}

/// A product plan that takes its whole lane on every host: an inner
/// product's, whose route decides no width, so the lane is reserved for it.
///
/// Why not the plan of the product itself: tcontract may decide its width
/// from times fitted to the host's CPU, so the width is no fixed input.
fn whole_lane_plan(input: DenseRead<'_>) -> Arc<ErasedPlan> {
    let job = DenseGemmBatchJob {
        dst_offset: 0,
        lhs_offset: 0,
        rhs_offset: 0,
        rows: 1,
        contracted: 2,
        cols: 1,
    };
    let geometry = Geometry::new(&job, [MatrixOp::Identity; 2]).unwrap();
    match input {
        DenseRead::F64(_) => f64::plan(geometry),
        DenseRead::C64(_) => Complex64::plan(geometry),
        _ => unreachable!("the fixtures are f64 and c64"),
    }
    .unwrap()
}

/// One composite job of `F` on `input` as the lane model sees it on
/// [`flat_engine`]: its serial time, its stage widths and modeled time on
/// a four-slot lane, and its stage widths on a one-slot lane. Product `k`
/// holds a [`whole_lane_plan`] if `wide[k]`, otherwise no plan, which is one
/// slot.
fn composite_model<F: FactorInto>(
    input: DenseRead<'_>,
    wide: [bool; 2],
) -> (Duration, Grant, Duration, Grant) {
    let mut engine = flat_engine(4);
    let model = engine.batch_policy().model;
    let mut dests = [FactorDest::new(
        [None, None, None],
        FactorPlacement::AsComputed,
    )];
    let mut jobs = into_jobs::<F>(&[input], &mut dests);
    jobs[0].plans = wide.map(|wide| wide.then(|| whole_lane_plan(input)));
    let (op, job) = (IntoBlocks::<F>(PhantomData), &jobs[0]);
    engine
        .with_linalg_pool(|exec, _| {
            let serial = op.serial(0, job, &model, op.work(0, job));
            let wide = op.grant(0, job, exec, 4, serial);
            let item = op.item(0, job, exec, serial, wide);
            Ok((serial, wide, item, op.grant(0, job, exec, 1, serial)))
        })
        .unwrap()
}

/// Purpose: a composite job's lane model is the sum of its sequential
/// stages, each priced by its own provider at its own width: the
/// factorization at the work model's rate with tlinalg's width for its
/// own estimates, each product at tcontract's GEMM rate with its own
/// plan's width, each parallel stage paying its own dispatch, the serial
/// time the stages' sum, and a job whose every stage is serial costing
/// that sum. On [`flat_engine`] a factorization of total work `t` and
/// payback `p` takes `t` ns and every slot when `p >= 300`, and a
/// product of weighted work `w` takes `2 w ns_per_flop` ns; the fixture
/// gives each product a plan of one slot or of the whole lane:
/// - `exp` f64 `60 x 60`: eigh `60^3 = 216000`, payback `129.6`
///   (serial); product `Y Y^H` of work `216000` (parallel);
/// - `exp` c64 `60 x 60`: eigh `4 * 216000`, payback `518.4` (parallel);
///   the product four times the f64 work (parallel), two dispatches;
/// - left polar f64 `200 x 16`: SVD `200 * 16 * 16 = 51200`, payback
///   `30.72` (serial); `W = U Vh` of work `200 * 16 * 16` (parallel);
///   `P = X^H X` of work `16^3` (serial);
/// - right polar c64 `16 x 200`: SVD `4 * 51200`, payback `122.88`
///   (serial); `W` of work `4 * 16 * 16 * 200` and `P = X X^H` of work
///   `4 * 16^3` (both parallel), where the left orientation's `n x n`
///   product would be `4 * 200 * 16 * 200`;
/// - `exp` f64 `8 x 8`: eigh `512`, product `512` (both serial).
///
/// On a one-slot lane every stage is serial.
#[test]
fn composite_jobs_cost_each_stage_at_its_own_width() {
    let npf = tcontract::ns_per_flop();
    let ns = |x: f64| Duration::from_secs_f64(x * 1e-9);
    let gemm = |work: f64| ns(2.0 * work * npf);
    let d = Duration::from_nanos(100);
    let real = vec![0.0_f64; 3600];
    let complex = vec![Complex64::new(0.0, 0.0); 3600];
    let f64_of = |shape: &'static [usize], strides: &'static [usize]| {
        DenseRead::F64(DenseView::new(&real[..shape[0] * shape[1]], shape, strides, 0).unwrap())
    };
    let c64_of = |shape: &'static [usize], strides: &'static [usize]| {
        DenseRead::C64(DenseView::new(&complex[..shape[0] * shape[1]], shape, strides, 0).unwrap())
    };
    let rows = [
        (
            composite_model::<ExpViaEigh>(f64_of(&[60, 60], &[1, 60]), [true, false]),
            (
                ns(216000.0) + gemm(216000.0),
                [1, 4, 1],
                ns(216000.0) + gemm(216000.0) / 4 + d,
            ),
        ),
        (
            composite_model::<ExpViaEigh>(c64_of(&[60, 60], &[1, 60]), [true, false]),
            (
                ns(864000.0) + gemm(864000.0),
                [4, 4, 1],
                ns(864000.0) / 4 + d + gemm(864000.0) / 4 + d,
            ),
        ),
        (
            composite_model::<Polar<true>>(f64_of(&[200, 16], &[1, 200]), [true, false]),
            (
                ns(51200.0) + gemm(51200.0) + gemm(4096.0),
                [1, 4, 1],
                ns(51200.0) + gemm(51200.0) / 4 + d + gemm(4096.0),
            ),
        ),
        (
            composite_model::<Polar<false>>(c64_of(&[16, 200], &[1, 16]), [true, true]),
            (
                ns(204800.0) + gemm(204800.0) + gemm(16384.0),
                [1, 4, 4],
                ns(204800.0) + gemm(204800.0) / 4 + d + gemm(16384.0) / 4 + d,
            ),
        ),
        (
            composite_model::<ExpViaEigh>(f64_of(&[8, 8], &[1, 8]), [false, false]),
            (ns(512.0) + gemm(512.0), [1, 1, 1], ns(512.0) + gemm(512.0)),
        ),
    ];
    for (row, ((serial, wide, item, narrow), expected)) in rows.into_iter().enumerate() {
        assert_eq!((serial, wide, item), expected, "row {row}");
        assert_eq!(narrow, [1; STAGES], "row {row}");
    }
}

/// Purpose: the products a composite job's stages price are the ones
/// its geometries run, `rows * contracted * cols` each.
#[test]
fn stage_works_are_the_geometries_products() {
    fn check<F: FactorInto>(dims: [usize; 2]) {
        let (_, works) = F::stage_works::<f64>(dims[0], dims[1]).unwrap();
        let geometries = F::geometries(dims).unwrap();
        for (work, geometry) in works.iter().zip(geometries) {
            let expected = geometry.map_or(0.0, |g| g.mkn.iter().map(|&e| e as f64).product());
            assert_eq!(*work, expected, "{dims:?}");
        }
    }
    for dims in [[7, 3], [40, 40], [5, 1]] {
        check::<Polar<true>>(dims);
    }
    for dims in [[3, 7], [40, 40], [1, 5]] {
        check::<Polar<false>>(dims);
    }
    for dims in [[9, 9], [1, 1]] {
        check::<ExpViaEigh>(dims);
    }
}

/// The `[m, n]` destination output extents of one input of
/// factorization `op` (`exp`, left or right polar).
fn composite_outputs(op: crate::DenseFactorization, [m, n]: [usize; 2]) -> Vec<[usize; 2]> {
    use crate::DenseFactorization as Op;
    match op {
        Op::ExpViaEigh => vec![[m, m]],
        Op::LeftPolar => vec![[m, n], [n, n]],
        Op::RightPolar => vec![[m, m], [m, n]],
        op => unreachable!("{op:?} is not composite"),
    }
}

/// Lanes of a batch: each one's share and jobs.
type Lanes = Vec<(usize, Vec<usize>)>;

/// Runs a destination batch of composite `op` (factorization `F`) on
/// zero f64 inputs of matrix extents `dims`, all held in one buffer, on
/// [`flat_engine`]`(4)`: through the native destination entry
/// [`factorize_into`] under its Auto policy (`entry`), or through the lane
/// driver on jobs planned as that entry plans them. Returns, from the
/// driver, the placement (each lane's share and jobs), after checking
/// that the jobs of one lane, and only those, shared its lane setup; from
/// the entry, the jobs each lane setup solved (the owner records of the
/// inputs' payloads). Every job must succeed.
fn composite_lanes<F: FactorInto>(
    op: crate::DenseFactorization,
    dims: &[[usize; 2]],
    entry: bool,
) -> Lanes {
    let starts: Vec<usize> = dims
        .iter()
        .scan(0, |at, [m, n]| {
            let start = *at;
            *at += m * n;
            Some(start)
        })
        .collect();
    let data = vec![0.0_f64; dims.iter().map(|[m, n]| m * n).sum::<usize>()];
    let strides: Vec<[usize; 2]> = dims.iter().map(|&[m, _]| [1, m]).collect();
    let inputs: Vec<DenseRead<'_>> = (0..dims.len())
        .map(|j| {
            let view = DenseView::new(&data, &dims[j], &strides[j], starts[j]).unwrap();
            DenseRead::F64(view)
        })
        .collect();
    let shapes: Vec<Vec<[usize; 2]>> = dims.iter().map(|&d| composite_outputs(op, d)).collect();
    let out_strides: Vec<Vec<[usize; 2]>> = shapes
        .iter()
        .map(|outs| outs.iter().map(|&[m, _]| [1, m]).collect())
        .collect();
    let mut outputs: Vec<Vec<Vec<f64>>> = shapes
        .iter()
        .map(|outs| outs.iter().map(|[m, n]| vec![0.0; m * n]).collect())
        .collect();
    let mut dests: Vec<FactorDest<'_>> = outputs
        .iter_mut()
        .enumerate()
        .map(|(j, outs)| {
            let mut slots: [Option<DenseWrite<'_>>; 3] = [None, None, None];
            for (k, out) in outs.iter_mut().enumerate() {
                let view =
                    crate::DenseViewMut::new(out, &shapes[j][k], &out_strides[j][k], 0).unwrap();
                slots[k] = Some(DenseWrite::F64(view));
            }
            FactorDest::new(slots, FactorPlacement::AsComputed)
        })
        .collect();
    let mut engine = flat_engine(4);
    if entry {
        let base = data.as_ptr() as usize;
        let range = base..base + data.len() * std::mem::size_of::<f64>();
        let mark = owners::mark();
        factorize_into(
            &mut engine,
            op,
            &inputs,
            &mut dests,
            &mut |_, _, outcome| {
                assert_eq!(outcome, Ok(()));
                Ok(())
            },
        )
        .unwrap();
        let mut lanes = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for record in owners::within(mark, range) {
            let offset = (record.input - base) / std::mem::size_of::<f64>();
            let job = starts.iter().position(|&start| start == offset).unwrap();
            lanes.entry(record.lane).or_default().push(job);
        }
        let mut groups: Vec<(usize, Vec<usize>)> = lanes
            .into_values()
            .map(|mut jobs| {
                jobs.sort_unstable();
                (0, jobs)
            })
            .collect();
        groups.sort();
        assert_eq!(
            groups.iter().map(|(_, jobs)| jobs.len()).sum::<usize>(),
            dims.len()
        );
        return groups;
    }
    let mut jobs = into_jobs::<F>(&inputs, &mut dests);
    let mut tables = LaneTables::default();
    driver::drive(
        &mut engine,
        &IntoBlocks::<F>(PhantomData),
        &mut jobs,
        &mut tables,
    )
    .unwrap();
    let placement = tables.placement();
    let lanes: Vec<(usize, Vec<usize>)> = (0..placement.lanes())
        .map(|l| (placement.share(l), placement.jobs(l).to_vec()))
        .collect();
    let mut setups = std::collections::BTreeSet::new();
    for (_, members) in &lanes {
        let setup = |j: usize| jobs[j].lane_seen.unwrap().0;
        assert!(members.iter().all(|&j| setup(j) == setup(members[0])));
        assert!(setups.insert(setup(members[0])), "one setup per lane");
    }
    assert!(jobs.iter().all(|job| job.outcome == Some(Ok(()))));
    lanes
}

/// The placement (each lane's share and jobs) of a destination batch of
/// composite `F` on f64 inputs of matrix extents `dims`, on
/// [`flat_engine`]`(4)`, every product holding a [`whole_lane_plan`]. The
/// search is not kept: a cached placement stands for the products' own plans.
fn stage_placement<F: FactorInto>(dims: &[[usize; 2]]) -> Lanes {
    use crate::lanes::LaneAllocationCache;
    use symtn_core::StructureCacheKind;
    let data = vec![0.0_f64; dims.iter().map(|[m, n]| m * n).max().unwrap()];
    let strides: Vec<[usize; 2]> = dims.iter().map(|&[m, _]| [1, m]).collect();
    let inputs: Vec<DenseRead<'_>> = dims
        .iter()
        .zip(&strides)
        .map(|(dims, strides)| {
            let len = dims[0] * dims[1];
            DenseRead::F64(DenseView::new(&data[..len], dims, strides, 0).unwrap())
        })
        .collect();
    let mut dests: Vec<FactorDest<'_>> = dims
        .iter()
        .map(|_| FactorDest::new([None, None, None], FactorPlacement::AsComputed))
        .collect();
    let mut jobs = into_jobs::<F>(&inputs, &mut dests);
    for job in &mut jobs {
        for plan in job.plans.iter_mut().flatten() {
            *plan = whole_lane_plan(job.input);
        }
    }
    let cache = LaneAllocationCache::new(StructureCacheKind::LaneAllocations, 0);
    let mut tables = LaneTables::default();
    flat_engine(4)
        .with_linalg_pool(|exec, _| {
            let op = IntoBlocks::<F>(PhantomData);
            driver::place(exec, &op, &jobs, &cache, &mut tables);
            Ok(())
        })
        .unwrap();
    let placement = tables.placement();
    (0..placement.lanes())
        .map(|l| (placement.share(l), placement.jobs(l).to_vec()))
        .collect()
}

/// Composite batches whose placements the stage model decides, each with
/// that placement when every product takes its whole lane; the scores are
/// at [`composite_batches_place_under_the_stage_model`].
fn composite_batches() -> [(crate::DenseFactorization, Vec<[usize; 2]>, Lanes); 5] {
    use crate::DenseFactorization as Op;
    let square = |ns: &[usize]| ns.iter().map(|&n| [n, n]).collect::<Vec<_>>();
    let tall = [[120, 60], [60, 30], [60, 30]];
    let wide = tall.map(|[m, n]| [n, m]);
    let polar = vec![(3, vec![0]), (1, vec![1, 2])];
    [
        (
            Op::ExpViaEigh,
            square(&[120, 80, 80, 79]),
            vec![(2, vec![0]), (2, vec![1, 2, 3])],
        ),
        (
            Op::ExpViaEigh,
            square(&[120, 80, 40, 40]),
            vec![(3, vec![0, 3]), (1, vec![1, 2])],
        ),
        (
            Op::ExpViaEigh,
            square(&[79, 70]),
            vec![(3, vec![0]), (1, vec![1])],
        ),
        (Op::LeftPolar, tall.to_vec(), polar.clone()),
        (Op::RightPolar, wide.to_vec(), polar),
    ]
}

/// Purpose: a destination composite batch is placed under its per-stage
/// model by every candidate that can win: the equal shares, the shared
/// reservation and the exclusive one each decide one of these batches, for
/// the Hermitian exponential and both polar orientations, and each layout
/// differs from the whole-job model's (every job on one four-slot lane) and
/// from the one the deciding candidate picks when it prices a job as its
/// serial time over its factorization's grant (stage pricing lost at that
/// scoring site).
///
/// Four slots of flat 100 ns dispatch (a factorization widens to its whole
/// lane from 300 ns of payback), one multiply-add per ns, every product
/// holding a [`whole_lane_plan`]. On `w` slots a stage of `t` ns costs
/// `t / w + 100` when it widens, `t` otherwise.
/// An `exp` of order `n` is an eigh of `n^3` ns, granted the lane only
/// when its payback `6e-4 n^3` reaches 300 ns (`n >= 80`), then a product
/// of `P_n = 2 n^3 p` ns at tcontract's `p` ns per flop, `p` in `[0.0185,
/// 0.032]`. A left polar of a tall `m x n` (a right polar of its
/// transpose prices the same) is an SVD of `m n^2` ns, granted the lane
/// only when its payback `6e-4 m n^2` reaches 300 ns, then `W` of `2 m
/// n^2 p` ns and `P` of `2 n^3 p` ns.
/// Scores are quoted at `p = 0.0185` / `0.032`:
/// - `exp [120, 80, 80, 79]`: two two-slot lanes, `[0]` and `[1, 2, 3]`,
///   score `2 (256200 + P_80 / 2) + 493039 + P_79 / 2 + 100 = 1033604 /
///   1054084`, against three lanes `[0] [1, 3] [2]` at `1042225 /
///   1069361` (`P_79 + 493039` and an `80` on one slot) and both
///   reservations at the same three-lane score. Pricing each job as its
///   serial time over its eigh's grant (the `79` as `493039 + P_79` on
///   the two-slot lane, its eigh's grant being one) raises the two-lane
///   score to `1042425 / 1069561` and the three lanes win.
/// - `exp [120, 80, 40, 40]`: the shared reservation, `3: [0, 3]` and
///   `1: [1, 2]`, score `576100 + P_120 / 3 + 100 + 64000 + P_40 / 3 +
///   100 = 662401 / 678529` (the `40`'s eigh stays serial), against one
///   four-slot lane at `710504 / 726488`; the exclusive one puts both
///   `40`s beside the `80`. Priced as its serial time on the reserved
///   lane, the `40` no longer joins it: `3: [0]`, `1: [1, 2, 3]`.
/// - `exp [79, 70]`: the exclusive reservation, `3: [0]` and `1: [1]`,
///   score `493039 + P_79 / 3 + 100 = 499219 / 503657`, against the two
///   two-slot lanes at `493039 + P_79 / 2 + 100 = 502260 / 508916`; the
///   shared one reserves all four slots and puts the `70` behind the `79`
///   (`843971 / 849615`). Priced as its serial time on its reserved lane,
///   the `79` gains nothing there and the two two-slot lanes win.
/// - left polar `[120 x 60, 60 x 30, 60 x 30]` and right polar of the
///   transposes: the exclusive reservation, `3: [0]` and `1: [1, 2]`,
///   score `432000 + 2 * 432000 p / 3 + 100 + 2 * 216000 p / 3 + 100 =
///   440192 / 446024` (the `120 x 60`'s SVD payback, `259.2` ns, keeps
///   it serial), against the baseline's `2: [0]`, `1: [1]`, `1: [2]` at
///   `444188 / 452936`; the shared one reserves every slot (`548090 /
///   553560`).
#[test]
fn composite_batches_place_under_the_stage_model() {
    use crate::DenseFactorization as Op;
    for (op, dims, expected) in composite_batches() {
        let placed = match op {
            Op::ExpViaEigh => stage_placement::<ExpViaEigh>(&dims),
            Op::LeftPolar => stage_placement::<Polar<true>>(&dims),
            _ => stage_placement::<Polar<false>>(&dims),
        };
        assert_eq!(placed, expected, "{op:?} {dims:?}");
    }
}

/// Purpose: the native destination entry under Auto solves a composite
/// batch on the lanes the driver places it on; the shares are not observed
/// through the entry, the jobs each lane solved are.
///
/// Why no fixed placement: the products run their own plans, whose widths
/// are the host's. More than one lane is certain only where every
/// factorization is serial (order below 80 at
/// [`composite_batches_place_under_the_stage_model`]'s scores): one lane
/// then takes at least their sum, more than two lanes take with every
/// product serial.
#[test]
fn composite_entry_runs_the_placed_lanes() {
    use crate::DenseFactorization as Op;
    for (op, dims, _) in composite_batches() {
        let run = |entry| match op {
            Op::ExpViaEigh => composite_lanes::<ExpViaEigh>(op, &dims, entry),
            Op::LeftPolar => composite_lanes::<Polar<true>>(op, &dims, entry),
            _ => composite_lanes::<Polar<false>>(op, &dims, entry),
        };
        let mut placed: Vec<_> = run(false).into_iter().map(|(_, jobs)| (0, jobs)).collect();
        placed.sort();
        let serial = dims.iter().all(|&[m, n]| m.min(n) < 80);
        assert!(placed.len() > 1 || !serial, "{op:?} {dims:?}: one lane");
        assert_eq!(run(true), placed, "{op:?} {dims:?}");
    }
}

/// Purpose: a null-basis batch whose every input has no null direction
/// (`m <= n`) runs no provider call, so it is priced as no work and kept
/// on one lane, owned and into destinations, however its extents
/// differ: here one `512 x 512` and 63 `32 x 32` inputs on 48 slots,
/// where pricing the skipped factorization of the `512` would reserve it
/// a 47-slot lane of its own and the others one slot.
#[test]
fn empty_null_bases_cost_nothing_and_keep_one_lane() {
    use crate::lanes::LaneAllocationCache;
    use symtn_core::StructureCacheKind;
    assert_eq!(QrNull::estimates::<f64>(512, 512), [0.0; 2]);
    assert_eq!(QrNull::estimates::<Complex64>(32, 40), [0.0; 2]);
    let dims: Vec<[usize; 2]> = std::iter::once([512, 512])
        .chain(std::iter::repeat_n([32, 32], 63))
        .collect();
    let data = vec![0.0_f64; 512 * 512];
    let strides: Vec<[usize; 2]> = dims.iter().map(|&[m, _]| [1, m]).collect();
    let inputs: Vec<DenseRead<'_>> = (0..dims.len())
        .map(|j| {
            let len = dims[j][0] * dims[j][1];
            DenseRead::F64(DenseView::new(&data[..len], &dims[j], &strides[j], 0).unwrap())
        })
        .collect();
    let owned: Vec<Job<'_>> = inputs
        .iter()
        .map(|&input| Job {
            input,
            strides: preflight::<QrNull>(input).unwrap(),
            outcome: None,
        })
        .collect();
    let mut dests: Vec<FactorDest<'_>> = inputs
        .iter()
        .map(|_| FactorDest::new([None, None, None], FactorPlacement::AsComputed))
        .collect();
    let into = into_jobs::<QrNull>(&inputs, &mut dests);
    let mut engine = flat_engine(48);
    let cache = LaneAllocationCache::new(StructureCacheKind::LaneAllocations, 0);
    engine
        .with_linalg_pool(|exec, _| {
            let mut tables = LaneTables::default();
            driver::place(
                exec,
                &Blocks::<QrNull>(PhantomData),
                &owned,
                &cache,
                &mut tables,
            );
            assert_eq!(tables.placement().lanes(), 1, "owned");
            driver::place(
                exec,
                &IntoBlocks::<QrNull>(PhantomData),
                &into,
                &cache,
                &mut tables,
            );
            assert_eq!(tables.placement().lanes(), 1, "into destinations");
            Ok(())
        })
        .unwrap();
}

/// Counts its `serial` calls; otherwise a modeled single-stage op.
struct CountsSerial(AtomicUsize);

impl BlockOp for CountsSerial {
    type Job = ();
    type Lane = ();
    const ENTRY: Entry = Entry::Linalg;
    const KIND: OpKind = OpKind::Factorization;
    const LABEL: &'static str = "counts_serial";

    fn work(&self, _: usize, _: &()) -> f64 {
        1e6
    }

    fn serial(&self, _: usize, _: &(), model: &WorkModel, work: f64) -> Duration {
        self.0.fetch_add(1, Ordering::Relaxed);
        driver::cost(Self::KIND, work, model)
    }

    fn grant(&self, _: usize, _: &(), _: &Exec<'_>, _: usize, _: Duration) -> Grant {
        [1; STAGES]
    }

    fn grant_key(&self, _: usize, _: &()) -> GrantKey {
        [0; 4]
    }

    fn lane(&self, _: &mut LaneMembers<'_, ()>, _: &Exec<'_>) {}

    fn run(&self, _: usize, _: &mut (), (): &mut (), _: Exec<'_>) -> Result<(), DenseError> {
        Ok(())
    }
}

/// Purpose: on a context of one slot the driver prices blocks by the
/// kind's cost alone and never evaluates a block's stage pricing; on a
/// wider context it prices every block through it.
#[test]
fn one_slot_contexts_skip_stage_pricing() {
    use crate::lanes::LaneAllocationCache;
    use symtn_core::StructureCacheKind;
    for (mut engine, priced) in [(CpuEngine::serial(), 0), (flat_engine(2), 5)] {
        let op = CountsSerial(AtomicUsize::new(0));
        let cache = LaneAllocationCache::new(StructureCacheKind::LaneAllocations, 0);
        let mut tables = LaneTables::default();
        engine
            .with_linalg_pool(|exec, _| {
                driver::place(exec, &op, &[(); 5], &cache, &mut tables);
                Ok(())
            })
            .unwrap();
        assert_eq!(op.0.load(Ordering::Relaxed), priced);
    }
}

/// Twelve slots whose dispatch cost rises faster than linearly past
/// eight (anchors 2: 300 ns, 4: 500 ns, 8: 3 us, 12: 12 us), at one
/// multiply-add per ns and no item overhead, so the best width of an
/// estimate moves inside the ceiling range.
fn rising_engine() -> CpuEngine {
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let anchors =
        [(2, 300), (4, 500), (8, 3000), (12, 12000)].map(|(w, ns)| (w, Duration::from_nanos(ns)));
    let row = WidthCosts::from_anchors(&anchors).unwrap();
    let pool = Pool::builder()
        .threads(12)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    let model = WorkModel::default()
        .with_muladds_per_ns(1.0)
        .with_item_overhead_ns(0.0);
    CpuEngine::new(pool).with_batch_policy(BatchPolicy::default().with_model(model))
}

/// `op`'s row of `len` widths for block `job` equals its grant at every
/// lane width `1..=len`.
fn assert_row<B: BlockOp>(op: &B, job: &B::Job, exec: &Exec<'_>, len: usize, case: &str) {
    let mut row = vec![[0; STAGES]; len];
    op.grant_row(0, job, exec, Duration::ZERO, &mut row, &mut Vec::new());
    let cells: Vec<Grant> = (1..=len)
        .map(|width| op.grant(0, job, exec, width, Duration::ZERO))
        .collect();
    assert_eq!(row, cells, "{case} len {len}");
}

/// Purpose: a factorization block's grant row, filled from one width
/// profile per estimate, is its per-width grant (the oracle: tlinalg's
/// width rule queried at each ceiling) at every lane width up to the
/// budget and past it, for single-stage and composite blocks of real and
/// complex scalars over a ramp of shapes on a dispatch-cost row whose
/// best width moves; and one slot everywhere on a token without a team.
#[test]
fn grant_rows_equal_the_per_width_grants() {
    fn single<F: Factor>(input: DenseRead<'_>, exec: &Exec<'_>, case: &str) {
        let job = Job {
            input,
            strides: preflight::<F>(input).unwrap(),
            outcome: None,
        };
        for len in [exec.budget(), exec.budget() + 2] {
            assert_row(&Blocks::<F>(PhantomData), &job, exec, len, case);
        }
    }
    fn composite<F: FactorInto>(input: DenseRead<'_>, exec: &Exec<'_>, case: &str) {
        let mut dests = [FactorDest::new(
            [None, None, None],
            FactorPlacement::AsComputed,
        )];
        let jobs = into_jobs::<F>(&[input], &mut dests);
        for len in [exec.budget(), exec.budget() + 2] {
            assert_row(&IntoBlocks::<F>(PhantomData), &jobs[0], exec, len, case);
        }
    }
    let real = vec![0.0_f64; 96 * 96];
    let complex = vec![Complex64::new(0.0, 0.0); 96 * 96];
    let check = |exec: &Exec<'_>| {
        for (m, n) in [
            (4, 4),
            (8, 8),
            (16, 16),
            (24, 24),
            (32, 32),
            (48, 48),
            (96, 96),
        ] {
            let (shape, strides) = ([m, n], [1, m]);
            let f = DenseRead::F64(DenseView::new(&real[..m * n], &shape, &strides, 0).unwrap());
            let c = DenseRead::C64(DenseView::new(&complex[..m * n], &shape, &strides, 0).unwrap());
            for (input, dtype) in [(f, "f64"), (c, "c64")] {
                let case = format!("{dtype} {m}x{n}");
                single::<Svd>(input, exec, &case);
                single::<Eigh>(input, exec, &case);
                single::<Qr>(input, exec, &case);
                single::<EigVals>(input, exec, &case);
                composite::<ExpViaEigh>(input, exec, &case);
            }
        }
        for (m, n) in [(64, 8), (96, 24), (8, 64), (24, 96)] {
            let (shape, strides) = ([m, n], [1, m]);
            let f = DenseRead::F64(DenseView::new(&real[..m * n], &shape, &strides, 0).unwrap());
            let c = DenseRead::C64(DenseView::new(&complex[..m * n], &shape, &strides, 0).unwrap());
            for (input, dtype) in [(f, "f64"), (c, "c64")] {
                let case = format!("{dtype} {m}x{n}");
                single::<Svd>(input, exec, &case);
                composite::<Polar<true>>(input, exec, &case);
                composite::<Polar<false>>(input, exec, &case);
            }
        }
    };
    let mut engine = rising_engine();
    engine
        .with_linalg_pool(|exec, _| {
            assert!(exec.token_ref().carries_team());
            check(exec);
            Ok(())
        })
        .unwrap();
    // The same costs through a plain token without the engine's team.
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let row = WidthCosts::new([Duration::from_nanos(300); 3]);
    let pool = Pool::builder()
        .threads(4)
        .dispatch_costs(DispatchCosts::new(row, row, row))
        .build()
        .unwrap();
    let borrowed = tcontract_exec::Pool::borrow(&pool);
    let plain = Exec::new(&borrowed, 4)
        .unwrap()
        .with_batch_policy(engine.batch_policy());
    assert!(!plain.token_ref().carries_team());
    check(&plain);
}

/// A factorization that fails on the first nonzero `1 x 1` item it is given,
/// naming its value: the provider's own failures do not tell items apart.
struct FailsOnNonzero;

fn nonzero_item(value: f64) -> DenseError {
    DenseError::Unsupported {
        op: "fails_on_nonzero",
        message: value.to_string(),
    }
}

impl Factor for FailsOnNonzero {
    const ENTRY: &'static str = "fails_on_nonzero";
    const OP: tlinalg::Op = tlinalg::Op::Qr;

    fn estimates<T: tlinalg::FaerScalar>(_: usize, _: usize) -> [f64; 2] {
        [1.0; 2]
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        unreachable!("a destination batch only")
    }
}

impl FactorInto for FailsOnNonzero {
    fn workspace<T: Scalar>(_: [usize; 2], _: usize, _: &Exec<'_>) -> tlinalg::Result<usize> {
        Ok(0)
    }

    fn scratch_len<T: Scalar>(_: [usize; 2], items: usize, _: FactorPlacement) -> usize {
        items
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        _: &mut FactorDest<'_>,
        _: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        _: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        compact_copy(raw, scratch);
        match scratch.iter().find(|&&value| value != T::ZERO) {
            Some(value) => Err(JobError::Output(nonzero_item(value.widen().re))),
            None => Ok(()),
        }
    }
}

/// Purpose: a cut input's one outcome is the failure of its lowest failing
/// piece, whichever lane ends first, and the outcomes of the inputs beside
/// it stay theirs. Four forced lanes cut nine items into three, two, two
/// and two; pieces one (items 3, 4) and three (items 7, 8) fail.
#[test]
fn cut_input_reports_its_lowest_failure() {
    let policy = BatchPolicy::new(tcontract_exec::BatchStrategy::Outer);
    let mut engine =
        CpuEngine::new(Pool::builder().threads(4).build().unwrap()).with_batch_policy(policy);
    let data = [[0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 7.0, 8.0], [0.0; 9]];
    let inputs = [0, 1].map(|index| {
        DenseRead::F64(DenseView::new(&data[index], &[1, 1, 9], &[1, 1, 1], 0).unwrap())
    });
    let mut dests =
        [0, 1].map(|_| FactorDest::new([None, None, None], FactorPlacement::AsComputed));
    let mut jobs = into_jobs::<FailsOnNonzero>(&inputs, &mut dests);
    driver::drive(
        &mut engine,
        &IntoBlocks::<FailsOnNonzero>(PhantomData),
        &mut jobs,
        &mut LaneTables::default(),
    )
    .unwrap();
    let outcomes: Vec<_> = jobs.into_iter().map(|job| job.outcome).collect();
    assert_eq!(
        outcomes,
        [
            Some(Err(FactorFailure::Output(nonzero_item(5.0)))),
            Some(Ok(()))
        ]
    );
}
