//! The recording writer, the forwarding executor and the fixtures the
//! chunk replay and member tests share.

use super::*;
use crate::kernel_adapter::movement::{Store, Write};
use crate::transform_structure::TreeTransformDirectItem;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread::ThreadId;
use symtn_dense::CpuEngine;
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy};

use super::super::writers::{inactive_role, scheduled_single, DestinationWriter, ReplayParts};

/// One destination element as the recording writer leaves it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Mark {
    pub(super) writes: u32,
    pub(super) worker: Option<ThreadId>,
}

/// A movement store that records each write's thread instead of a value.
enum Record {}

impl Store<f64> for Record {
    type Slot = Mark;

    fn put(slot: &mut Mark, _: f64) {
        slot.writes += 1;
        slot.worker = Some(std::thread::current().id());
    }
}

/// A writer that addresses exactly the elements the real writers address,
/// and records who wrote each and, per Single and scatter column, the
/// destination offset it writes and the budget it was offered.
/// `FIRST_TOUCH` is the destination kind it stands for: an owned output
/// when true, a caller-provided one otherwise.
pub(super) struct Recorder<'a, const FIRST_TOUCH: bool = false> {
    pub(super) parts: ReplayParts<'a, f64>,
    pub(super) offers: Mutex<Vec<(isize, usize)>>,
    pub(super) model_prepared: AtomicBool,
}

impl<'a> Recorder<'a> {
    pub(super) fn new(task: TreeTransformTaskView<'a, f64>) -> Self {
        Self::of_kind(task)
    }
}

impl<'a, const FIRST_TOUCH: bool> Recorder<'a, FIRST_TOUCH> {
    pub(super) fn of_kind(task: TreeTransformTaskView<'a, f64>) -> Self {
        Self {
            parts: ReplayParts::new(task),
            offers: Mutex::new(Vec::new()),
            model_prepared: AtomicBool::new(false),
        }
    }

    /// The destination offsets of the Singles and scatter columns, in the
    /// order the replay wrote them.
    pub(super) fn visits(&self) -> Vec<isize> {
        let offers = self.offers.lock().unwrap();
        offers.iter().map(|&(offset, _)| offset).collect()
    }

    /// The offered budgets, in destination order.
    pub(super) fn offers(&self) -> Vec<usize> {
        let mut offers = self.offers.lock().unwrap().clone();
        offers.sort_unstable();
        offers.into_iter().map(|(_, budget)| budget).collect()
    }
}

impl<const FIRST_TOUCH: bool> DestinationWriter<Mark, f64> for Recorder<'_, FIRST_TOUCH> {
    type Kernels = ();
    const FIRST_TOUCH: bool = FIRST_TOUCH;

    fn reads_destination(&self) -> bool {
        self.model_prepared.store(true, Ordering::Relaxed);
        false
    }

    // It stands for the built-in overwrite writers, which replay retained
    // plans: a planned item it records can widen, so it is offered a token.
    fn replays_plans(&self) -> bool {
        true
    }

    fn kernels(&self) {}

    fn direct(
        &self,
        _: &mut (),
        _: &mut Vec<isize>,
        item: TreeTransformDirectItem,
        src: &[f64],
        dst: &mut [Mark],
        dst_start: isize,
        exec: crate::host_pool::Exec<'_>,
        _: &mut crate::kernel_adapter::sealed::LeafGate<'_>,
        index: &mut [usize],
        rows: Option<core::ops::Range<usize>>,
    ) -> Result<(), OperationError> {
        let layouts = self.parts.layouts;
        let mut record =
            |role: crate::BakedFusedLayout<'_>, src: &[f64], dst_offset, src_offset| {
                let mut write = |part: crate::BakedFusedLayout<'_>, dst_shift, src_shift| {
                    span::<Record, _, f64>(
                        dst,
                        src,
                        part,
                        dst_offset - dst_start + dst_shift,
                        src_offset + src_shift,
                        &mut index[..part.dims().len()],
                        &Write(|value: f64| value),
                    );
                    Ok(())
                };
                match rows.clone() {
                    None => write(role, 0, 0),
                    Some(rows) => super::super::lanes::for_each_box(role, rows, write),
                }
            };
        match item {
            TreeTransformDirectItem::Inactive { layout, .. } => {
                record(
                    inactive_role(layouts, layout)?,
                    &[0.0],
                    layouts.entry(layout).offset,
                    0,
                )?;
            }
            TreeTransformDirectItem::Single { block, .. } => {
                let (dst_layout, src_layout, _) = scheduled_single(self.parts.blocks, block)?;
                self.offers
                    .lock()
                    .unwrap()
                    .push((layouts.entry(dst_layout).offset, exec.budget().get()));
                record(
                    layouts.role(dst_layout)?,
                    src,
                    layouts.entry(dst_layout).offset,
                    layouts.entry(src_layout).offset,
                )?;
            }
        }
        Ok(())
    }

    fn alpha(&self, _: usize) -> f64 {
        1.0
    }

    fn scatter(
        &self,
        _: &mut (),
        _: &mut Vec<isize>,
        dst_layout: usize,
        packed: &[f64],
        packed_offset: usize,
        dst: &mut [Mark],
        dst_start: isize,
        exec: crate::host_pool::Exec<'_>,
        _: &mut crate::kernel_adapter::sealed::LeafGate<'_>,
        index: &mut [usize],
        tile: Option<super::super::writers::TileRows<f64>>,
    ) -> Result<(), OperationError> {
        let layouts = self.parts.layouts;
        self.offers
            .lock()
            .unwrap()
            .push((layouts.entry(dst_layout).offset, exec.budget().get()));
        let role = layouts.role(dst_layout)?;
        let dst_offset = layouts.entry(dst_layout).offset - dst_start;
        let mut write = |part: crate::BakedFusedLayout<'_>, dst_shift, packed_shift| {
            span::<Record, _, f64>(
                dst,
                packed,
                part,
                dst_offset + dst_shift,
                offset_to_isize(packed_offset)? + packed_shift,
                &mut index[..part.dims().len()],
                &Write(|value: f64| value),
            );
            Ok(())
        };
        match tile {
            None => write(role, 0, 0),
            Some(tile) => {
                super::super::lanes::for_each_box(role, tile.rows.clone(), |part, d, p| {
                    write(part, d, p - tile.rows.start as isize)
                })
            }
        }
    }
}

/// Destination element addresses of a block `(offset, dims, strides)`.
pub(super) fn addresses(offset: usize, dims: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut out = vec![offset];
    for (&dim, &stride) in dims.iter().zip(strides) {
        out = out
            .iter()
            .flat_map(|&base| (0..dim).map(move |i| base + i * stride))
            .collect();
    }
    out
}

/// Columns of the interleaved blocks.
pub(super) const COLUMNS: usize = 32;

/// Two `[2, COLUMNS]` blocks of row stride 4 interleave, a Single and a
/// Multi group's first column; the group's second column, `[2, COLUMNS]` of
/// row stride 2, fuses to one contiguous run; with `injective`, a Single
/// over the injective `[3, 2]` / `[2, 3]` layout follows.
/// Returns the destination blocks `(offset, dims, strides)`, the structures
/// and the transform.
#[allow(clippy::type_complexity)]
pub(super) fn interleaved_blocks(
    injective: bool,
) -> (
    Vec<(usize, [usize; 2], [usize; 2])>,
    Arc<BlockStructure>,
    Arc<BlockStructure>,
    TreeTransformStructure<f64>,
) {
    let mut blocks = vec![
        (0, [2, COLUMNS], [1, 4]),
        (2, [2, COLUMNS], [1, 4]),
        (4 * COLUMNS, [2, COLUMNS], [1, 2]),
    ];
    if injective {
        blocks.push((6 * COLUMNS, [3, 2], [2, 3]));
    }
    let dst = Arc::new(
        BlockStructure::from_blocks_with_rank(
            2,
            blocks
                .iter()
                .enumerate()
                .map(|(key, &(offset, dims, strides))| {
                    BlockSpec::with_key(
                        BlockKey::ordinal(key),
                        dims.to_vec(),
                        strides.to_vec(),
                        offset,
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap(),
    );
    let src = Arc::new(
        BlockStructure::packed_column_major(2, blocks.iter().map(|&(_, dims, _)| dims.to_vec()))
            .unwrap(),
    );
    let mut specs = vec![
        TreeTransformBlockSpec::single(0, 0, -2.0),
        TreeTransformBlockSpec::multi(vec![1, 2], vec![1, 2], vec![1.0, 2.0, 3.0, 4.0]),
    ];
    if injective {
        specs.push(TreeTransformBlockSpec::single(3, 3, 1.0));
    }
    let transform = TreeTransformStructure::compile_structures(&dst, &src, &specs).unwrap();
    (blocks, dst, src, transform)
}

/// Every addressed element of `blocks` is written exactly once, and
/// nothing else is.
#[allow(clippy::type_complexity)]
pub(super) fn assert_written_once(blocks: &[(usize, [usize; 2], [usize; 2])], marks: &[Mark]) {
    let mut addressed = vec![false; marks.len()];
    for &(offset, dims, strides) in blocks {
        for at in addresses(offset, &dims, &strides) {
            addressed[at] = true;
        }
    }
    for (at, mark) in marks.iter().enumerate() {
        assert_eq!(mark.writes, u32::from(addressed[at]), "element {at}");
    }
}

/// An eager-policy engine of `threads` workers under `strategy`.
/// Its movement constants price every fork at zero, as its pool declares.
pub(super) fn engine(threads: usize, strategy: CpuBatchStrategy) -> CpuEngine {
    let mut engine = crate::host_pool::eager_test_engine(threads)
        .with_batch_policy(CpuBatchPolicy::new(strategy));
    super::super::movement_width::install_test_constants(&mut engine, Some(0.0));
    engine
}

/// The error a test executor injects for recoupling group `group`.
pub(super) fn injected(group: usize) -> DenseError {
    DenseError::Unsupported {
        op: "spy",
        message: format!("group {group}"),
    }
}

/// A custom executor forwarding each batch job to the built-in executor:
/// each GEMM records its label and fails when that label is in `fail`.
/// The label is the coefficients' first value (the fixture's group label)
/// plus ten times the member, read as the packed source's first value over
/// [`MEMBER_SPAN`] (the fixtures give member `b` the source values
/// `b MEMBER_SPAN + 1, ...`).
#[derive(Default)]
pub(super) struct Forwarding {
    pub(super) inner: DefaultDenseExecutor,
    pub(super) fail: Vec<usize>,
    pub(super) attempts: Mutex<Vec<usize>>,
}

/// The source value span of one member in the failure fixtures.
pub(super) const MEMBER_SPAN: f64 = 1000.0;

impl Forwarding {
    /// The labels attempted, in submission order.
    pub(super) fn attempts(&self) -> Vec<usize> {
        self.attempts.lock().unwrap().clone()
    }

    /// Records the GEMM over `lhs` and `rhs` and fails it when its label is
    /// in `fail`.
    fn attempt(&self, lhs: Option<f64>, rhs: Option<f64>) -> Result<(), DenseError> {
        let Some(label) = rhs else {
            return Ok(());
        };
        let member = lhs.map_or(0, |value| (value / MEMBER_SPAN) as usize);
        let label = label as usize + 10 * member;
        self.attempts.lock().unwrap().push(label);
        if self.fail.contains(&label) {
            return Err(injected(label));
        }
        Ok(())
    }
}

/// The value of an `f64` operand at element `offset` past its view's own.
fn first(read: &DenseRead<'_>, offset: usize) -> Option<f64> {
    match read {
        DenseRead::F64(view) => view.data().get(view.offset() + offset).copied(),
        _ => None,
    }
}

impl DenseExecutor for Forwarding {
    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        self.inner
            .dot_general_into(engine, output, lhs, rhs, config)
    }

    fn matmul_batch_axpby_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        jobs: &[DenseGemmBatchJob],
        runs: &[usize],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError> {
        let _ = runs;
        let mut output = output;
        // One job at a time, so a failing label stops the batch after the
        // jobs before it ran, as a per-GEMM executor would.
        for job in jobs {
            self.attempt(first(&lhs, job.lhs_offset), first(&rhs, job.rhs_offset))?;
            let job = std::slice::from_ref(job);
            macro_rules! one {
                ($($variant:ident),*) => {
                    match &mut output {
                        $(DenseWrite::$variant(view) => {
                            let (shape, strides, offset) =
                                (view.shape().to_vec(), view.strides().to_vec(), view.offset());
                            let view = DenseViewMut::new(view.data_mut(), &shape, &strides, offset)?;
                            self.inner.matmul_batch_axpby_into(
                                engine,
                                DenseWrite::$variant(view),
                                lhs,
                                rhs,
                                job,
                                &[1],
                                ops,
                                alpha,
                                beta,
                            )?
                        })*
                        _ => unreachable!("the fixtures are floating"),
                    }
                };
            }
            one!(F32, F64, C32, C64);
        }
        Ok(())
    }
}

/// Two Multi groups `1` and `2` interleave in `[0, 63]` and group `3` owns
/// `[64, 95]`; each group's label is its coefficients' first value. Blocks
/// of 32 elements keep every GEMM's estimate nonzero.
pub(super) fn two_lane_fixture() -> (
    Arc<BlockStructure>,
    Arc<BlockStructure>,
    TreeTransformStructure<f64>,
) {
    let dst = Arc::new(custom_structure(vec![
        block(0, 32, 2, 0),
        block(1, 32, 2, 1),
        block(2, 32, 1, 64),
    ]));
    let src = Arc::new(BlockStructure::packed_column_major(1, vec![vec![32]; 6]).unwrap());
    let transform = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[
            TreeTransformBlockSpec::multi(vec![0], vec![0, 1], vec![1.0, -1.0]),
            TreeTransformBlockSpec::multi(vec![1], vec![2, 3], vec![2.0, 1.0]),
            TreeTransformBlockSpec::multi(vec![2], vec![4, 5], vec![3.0, 1.0]),
        ],
    )
    .unwrap();
    (dst, src, transform)
}

/// The group message of an injected error.
pub(super) fn group_of(error: OperationError) -> String {
    match error {
        OperationError::Dense(DenseError::Unsupported { op: "spy", message }) => message,
        other => panic!("not an injected error: {other:?}"),
    }
}

/// A `threads`-worker engine under `strategy` whose every dispatch kind
/// costs `ns` at every width.
pub(super) fn flat_engine(threads: usize, ns: u64, strategy: CpuBatchStrategy) -> CpuEngine {
    let flat = tenferro_cpu::threadteam::WidthCosts::flat(Duration::from_nanos(ns));
    let mut engine = CpuEngine::new(
        symtn_dense::Pool::builder()
            .threads(threads)
            .dispatch_costs(tenferro_cpu::threadteam::DispatchCosts::new(
                flat, flat, flat,
            ))
            .build()
            .unwrap(),
    )
    .with_batch_policy(CpuBatchPolicy::new(strategy));
    super::super::movement_width::install_test_constants(&mut engine, Some(ns as f64));
    engine
}

/// A coefficient whose action on the source value `40` panics.
#[derive(Clone, Copy)]
pub(super) struct Panicking(pub(super) f64);

impl RecouplingCoefficientAction<Panicking> for f64 {
    fn scale_by_coefficient(self, coefficient: Panicking) -> Self {
        assert!(self != 40.0, "a failing movement");
        self * coefficient.0
    }

    fn coefficient_as_data(coefficient: Panicking) -> Self {
        coefficient.0
    }
}

/// The recording replay of `transform`: the budget each Single and scatter
/// column was offered, in destination order, and every element's mark.
pub(super) fn recorded(
    engine: &mut CpuEngine,
    transform: &TreeTransformStructure<f64>,
    dst: &Arc<BlockStructure>,
    src: &Arc<BlockStructure>,
) -> (Vec<usize>, Vec<Mark>) {
    let task = transform.task_view().unwrap();
    let mut workspace = TreeTransformWorkspace::default();
    ensure_recoupling_coefficients(&mut workspace, task, transform.identity_marker()).unwrap();
    let source = vec![0.0; src.required_len()];
    let mut marks = vec![Mark::default(); dst.required_len()];
    let recorder = Recorder::new(task);
    super::super::replay(
        engine,
        &mut DefaultDenseExecutor::new(),
        &mut workspace,
        task,
        transform.parallel_schedule(),
        &mut marks,
        &source,
        &recorder,
        &mut (),
        None,
    )
    .unwrap();
    (recorder.offers(), marks)
}
