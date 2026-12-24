//! The one `DenseExecutor` test double of symtn-matrixalgebra.
//!
//! Each entry point has a scripted [`Action`]: forward the whole batch to
//! the wrapped `DefaultDenseExecutor`, solve it one input at a time through
//! this executor's per-input entries ([`Op::Svd`], [`Op::QrInto`], ...), or
//! panic. Faults fail chosen calls with a backend error (a per-input entry's
//! fault is that input's outcome), and an [`Observer`] can inspect arguments
//! and outputs, or answer a per-input call itself. Every entry is counted
//! where it enters, before its action runs.
//!
//! The crate's unit tests use it as `crate::tests::scripted_executor`;
//! integration tests include this file with `#[path]`.

#![allow(dead_code)]

use std::ops::{Deref, DerefMut};
use symtn_dense::Engine;

use symtn_dense::{
    DefaultDenseExecutor, DenseBackend, DenseDotConfig, DenseError, DenseExecutor,
    DenseFactorization, DenseGemmBatchJob, DenseLinalgScopeBody, DenseRead, DenseScalar,
    DenseTensor, DenseWrite, FactorDest, FactorFailure, MatrixOp,
};

/// One scripted executor entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Svd,
    SvdInto,
    SvdVals,
    SvdFullOwned,
    Qr,
    QrInto,
    Eigh,
    EighInto,
    EighVals,
    Eig,
    EigVals,
    Solve,
    DotGeneral,
    FactorizeBatch,
    FactorizeBatchInto,
    MatmulBatch,
}

const OPS: usize = 16;

/// What an entry point does once counted, faults and the observer allowing.
#[derive(Clone, Copy, Debug)]
pub enum Action {
    /// Call the wrapped executor's entry.
    Forward,
    /// For the factorization batches, one input at a time through the
    /// per-input entries; for solves, the refusal of an executor without
    /// them; every other entry forwards.
    Default,
    /// Panic with the message: the test must not reach this entry.
    Panic(&'static str),
}

/// Calls per entry point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub svd: usize,
    pub svd_into: usize,
    pub svd_vals: usize,
    pub svd_full: usize,
    pub qr: usize,
    pub qr_into: usize,
    pub eigh: usize,
    pub eigh_into: usize,
    pub eigh_vals: usize,
    pub eig: usize,
    pub eig_vals: usize,
    pub solve: usize,
    pub dot_general: usize,
    pub factorize_batch: usize,
    pub factorize_batch_into: usize,
    pub matmul_batch: usize,
}

impl Counts {
    fn slot(&mut self, op: Op) -> &mut usize {
        match op {
            Op::Svd => &mut self.svd,
            Op::SvdInto => &mut self.svd_into,
            Op::SvdVals => &mut self.svd_vals,
            Op::SvdFullOwned => &mut self.svd_full,
            Op::Qr => &mut self.qr,
            Op::QrInto => &mut self.qr_into,
            Op::Eigh => &mut self.eigh,
            Op::EighInto => &mut self.eigh_into,
            Op::EighVals => &mut self.eigh_vals,
            Op::Eig => &mut self.eig,
            Op::EigVals => &mut self.eig_vals,
            Op::Solve => &mut self.solve,
            Op::DotGeneral => &mut self.dot_general,
            Op::FactorizeBatch => &mut self.factorize_batch,
            Op::FactorizeBatchInto => &mut self.factorize_batch_into,
            Op::MatmulBatch => &mut self.matmul_batch,
        }
    }

    pub fn get(mut self, op: Op) -> usize {
        *self.slot(op)
    }

    /// Calls summed over `ops`.
    pub fn of(self, ops: &[Op]) -> usize {
        ops.iter().map(|&op| self.get(op)).sum()
    }
}

/// Fails the `nth` call (1-based, counted over `ops` together), or every call
/// when `nth` is `None`, with `DenseError::Backend { op: label, message }`.
#[derive(Clone, Copy, Debug)]
pub struct Fault {
    pub ops: &'static [Op],
    pub nth: Option<usize>,
    pub label: &'static str,
    pub message: &'static str,
}

/// The arguments of one call, lent to the [`Observer`] before it runs.
pub enum Call<'c, 'v> {
    /// One input of the owned batch's per-input route (see [`owned_op`]).
    Read(Op, &'c DenseRead<'v>),
    /// One input of the destination batch's per-input route (see
    /// [`into_op`]), with its destination's outputs in the op's order.
    Into(Op, &'c DenseRead<'v>, &'c [&'c DenseWrite<'v>]),
    Solve {
        a: &'c DenseRead<'v>,
        b: &'c DenseRead<'v>,
        x: &'c DenseWrite<'v>,
    },
    Gemm {
        lhs: &'c DenseRead<'v>,
        rhs: &'c DenseRead<'v>,
        config: &'c DenseDotConfig,
    },
}

/// A reply that replaces the scripted action: owned outputs (empty for a
/// destination entry, which is then left unwritten) or an error.
pub type Reply = Result<Vec<DenseTensor>, DenseError>;

/// Per-test observation and scripting. Every method defaults to doing nothing.
pub trait Observer {
    /// Sets the actions and faults this double starts with.
    fn script(_executor: &mut Script) {}

    /// Sees a call after counting, panics and faults, before its action;
    /// `Some` answers the call instead of the action.
    fn call(&mut self, _call: Call<'_, '_>) -> Option<Reply> {
        None
    }

    /// Sees the owned outputs of one input of the owned batch's per-input
    /// route; a forwarded `factorize_batch` has [`Observer::batch_outcome`].
    fn outputs(&mut self, _op: Op, _outputs: &[DenseTensor]) {}

    /// Stands between a forwarded `factorize_batch` and its caller's sink:
    /// sees each delivered outcome and decides what the caller receives.
    fn batch_outcome(
        &mut self,
        index: usize,
        outcome: Reply,
        sink: &mut BatchSink<'_>,
    ) -> Result<(), DenseError> {
        sink(index, outcome)
    }

    /// Stands between a forwarded `factorize_batch_into` and its caller's
    /// sink: sees each delivered destination and outcome and decides what
    /// the caller receives, then may replace the batch's own result.
    fn batch_into_outcome(
        &mut self,
        index: usize,
        dest: &mut FactorDest<'_>,
        outcome: Result<(), FactorFailure>,
        sink: &mut BatchIntoSink<'_>,
    ) -> Result<(), DenseError> {
        sink(index, dest, outcome)
    }

    /// The result a forwarded `factorize_batch_into` returns, given the
    /// wrapped executor's.
    fn batch_into_result(&mut self, result: Result<(), DenseError>) -> Result<(), DenseError> {
        result
    }

    /// Runs after a `with_linalg_scope` body, with the counts so far; an
    /// error replaces the scope's result, as a backend admission refused at
    /// scope exit would.
    fn scope_exit(&mut self, _counts: Counts) -> Result<(), DenseError> {
        Ok(())
    }
}

/// A `factorize_batch` caller's outcome sink.
pub type BatchSink<'s> =
    dyn FnMut(usize, Result<Vec<DenseTensor>, DenseError>) -> Result<(), DenseError> + 's;

/// A `factorize_batch_into` caller's sink.
pub type BatchIntoSink<'s> =
    dyn FnMut(usize, &mut FactorDest<'_>, Result<(), FactorFailure>) -> Result<(), DenseError> + 's;

impl Observer for () {}

/// The scripted part of a [`ScriptedExecutor`]: actions, faults and counts.
pub struct Script {
    pub inner: DefaultDenseExecutor,
    actions: [Action; OPS],
    pub faults: Vec<Fault>,
    pub counts: Counts,
}

impl Script {
    pub fn set(&mut self, op: Op, action: Action) -> &mut Self {
        self.actions[op as usize] = action;
        self
    }

    /// Sets `action` on every op in `ops`.
    pub fn set_all(&mut self, ops: &[Op], action: Action) -> &mut Self {
        for &op in ops {
            self.set(op, action);
        }
        self
    }

    pub fn fail(
        &mut self,
        ops: &'static [Op],
        nth: Option<usize>,
        label: &'static str,
        message: &'static str,
    ) -> &mut Self {
        self.faults.push(Fault {
            ops,
            nth,
            label,
            message,
        });
        self
    }

    /// Counts the call, then applies a panic action or a matching fault.
    fn enter(&mut self, op: Op) -> Result<Action, DenseError> {
        *self.counts.slot(op) += 1;
        let action = self.actions[op as usize];
        if let Action::Panic(message) = action {
            panic!("{message}");
        }
        for fault in &self.faults {
            if fault.ops.contains(&op)
                && fault.nth.is_none_or(|nth| self.counts.of(fault.ops) == nth)
            {
                return Err(DenseError::Backend {
                    backend: DenseBackend::Tenferro,
                    op: fault.label,
                    message: fault.message.to_string(),
                });
            }
        }
        Ok(action)
    }
}

/// See the module documentation. `Deref`s to its observer, so a test reads
/// what the observer recorded as fields of the executor.
pub struct ScriptedExecutor<O: Observer = ()> {
    pub script: Script,
    pub observer: O,
}

impl<O: Observer> ScriptedExecutor<O> {
    pub fn new(observer: O) -> Self {
        Self::with_inner(DefaultDenseExecutor::new(), observer)
    }

    pub fn with_inner(inner: DefaultDenseExecutor, observer: O) -> Self {
        let mut script = Script {
            inner,
            actions: [Action::Default; OPS],
            faults: Vec::new(),
            counts: Counts::default(),
        };
        O::script(&mut script);
        Self { script, observer }
    }

    pub fn counts(&self) -> Counts {
        self.script.counts
    }
}

impl<O: Observer + Default> Default for ScriptedExecutor<O> {
    fn default() -> Self {
        Self::new(O::default())
    }
}

impl<O: Observer> Deref for ScriptedExecutor<O> {
    type Target = O;
    fn deref(&self) -> &O {
        &self.observer
    }
}

impl<O: Observer> DerefMut for ScriptedExecutor<O> {
    fn deref_mut(&mut self) -> &mut O {
        &mut self.observer
    }
}

/// The per-input entry a factorization `op` counts as on the owned route.
fn owned_op(op: DenseFactorization) -> Op {
    match op {
        DenseFactorization::Svd => Op::Svd,
        DenseFactorization::SvdVals => Op::SvdVals,
        DenseFactorization::SvdFull => Op::SvdFullOwned,
        DenseFactorization::Eigh => Op::Eigh,
        DenseFactorization::EighVals => Op::EighVals,
        DenseFactorization::Eig => Op::Eig,
        DenseFactorization::EigVals => Op::EigVals,
        _ => Op::Qr,
    }
}

/// The per-input entry a factorization `op` counts as on the destination
/// route: the owned entry of the solve it runs, `QrInto` for the full QR
/// and null basis, `Solve` for the inverse.
fn into_op(op: DenseFactorization) -> Op {
    match op {
        DenseFactorization::LeftPolar | DenseFactorization::RightPolar => Op::Svd,
        DenseFactorization::ExpViaEigh => Op::Eigh,
        DenseFactorization::Inv => Op::Solve,
        DenseFactorization::QrFull | DenseFactorization::QrNull => Op::QrInto,
        other => owned_op(other),
    }
}

/// A solve left at `Default`: the refusal of an executor without linear
/// solves.
fn solveless() -> DenseError {
    DenseError::Unsupported {
        op: "solve_batch_into",
        message: "executor does not implement linear solves".to_string(),
    }
}

/// The label of a placed reply's malformed-output errors.
fn output_label(entry: Op) -> &'static str {
    match entry {
        Op::Svd | Op::SvdFullOwned => "svd_into",
        Op::Eigh => "eigh_into",
        _ => "qr_into",
    }
}

/// Writes an observer's owned reply into `dest` (as computed) as a custom
/// executor would, refusing outputs that do not fit: the count, then per
/// output its dtype, shape and length.
fn place_reply(
    entry: Op,
    tensors: &[DenseTensor],
    dest: &mut FactorDest<'_>,
) -> Result<(), DenseError> {
    assert_eq!(
        dest.placement(),
        symtn_dense::FactorPlacement::AsComputed,
        "scripted replies are placed as computed"
    );
    let label = output_label(entry);
    let outputs: Vec<&mut DenseWrite<'_>> = dest.outputs_mut().iter_mut().flatten().collect();
    if outputs.len() != tensors.len() {
        return Err(symtn_dense::arity_mismatch(
            label,
            outputs.len(),
            tensors.len(),
        ));
    }
    for (tensor, output) in tensors.iter().zip(outputs) {
        fn copy<T: Copy>(
            label: &'static str,
            source: &[T],
            shape: &[usize],
            view: &mut symtn_dense::DenseViewMut<'_, T>,
        ) -> Result<(), DenseError> {
            symtn_dense::check_contiguous_output(label, source.len(), shape, view.shape())?;
            let offset = view.offset();
            view.data_mut()[offset..offset + source.len()].copy_from_slice(source);
            Ok(())
        }
        let shape = tensor.shape();
        match output {
            DenseWrite::F32(view) => copy(label, tensor.as_f32_slice()?, shape, view)?,
            DenseWrite::F64(view) => copy(label, tensor.as_f64_slice()?, shape, view)?,
            DenseWrite::C32(view) => copy(label, tensor.as_c32_slice()?, shape, view)?,
            DenseWrite::C64(view) => copy(label, tensor.as_c64_slice()?, shape, view)?,
            _ => unreachable!("factor destinations are floating"),
        }
    }
    Ok(())
}

impl<O: Observer> DenseExecutor for ScriptedExecutor<O> {
    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        self.script.enter(Op::DotGeneral)?;
        if let Some(reply) = self.observer.call(Call::Gemm {
            lhs: &lhs,
            rhs: &rhs,
            config,
        }) {
            return reply.map(drop);
        }
        self.script
            .inner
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
        members: usize,
        strides: [usize; 3],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError> {
        self.script.enter(Op::MatmulBatch)?;
        self.script.inner.matmul_batch_axpby_into(
            engine, output, lhs, rhs, jobs, runs, members, strides, ops, alpha, beta,
        )
    }

    /// `Forward` runs the wrapped executor's batch (the native lanes)
    /// through [`Observer::batch_outcome`]; `Default` solves one input at a
    /// time, each counted as its per-input entry ([`owned_op`]), failed by
    /// its faults as that input's outcome, answered by [`Observer::call`] or
    /// solved as a one-input wrapped batch and shown to
    /// [`Observer::outputs`].
    fn factorize_batch(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        inputs: &[DenseRead<'_>],
        sink: &mut BatchSink<'_>,
    ) -> Result<(), DenseError> {
        match self.script.enter(Op::FactorizeBatch)? {
            Action::Forward => {
                let observer = &mut self.observer;
                self.script
                    .inner
                    .factorize_batch(engine, op, inputs, &mut |index, outcome| {
                        observer.batch_outcome(index, outcome, sink)
                    })
            }
            _ => {
                for (index, input) in inputs.iter().enumerate() {
                    let outcome = self.owned_one(engine, op, input);
                    sink(index, outcome)?;
                }
                Ok(())
            }
        }
    }

    /// `Forward` runs the wrapped executor's destination entry (the native
    /// lanes) through [`Observer::batch_into_outcome`]; `Default` solves one
    /// input at a time as [`Self::factorize_batch`]'s `Default` does, each
    /// counted as [`into_op`], a reply leaving its destination unwritten.
    fn factorize_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        inputs: &[DenseRead<'_>],
        dests: &mut [FactorDest<'_>],
        sink: &mut BatchIntoSink<'_>,
    ) -> Result<(), DenseError> {
        match self.script.enter(Op::FactorizeBatchInto)? {
            Action::Forward => {
                let observer = &mut self.observer;
                let result = self.script.inner.factorize_batch_into(
                    engine,
                    op,
                    inputs,
                    dests,
                    &mut |index, dest, outcome| {
                        observer.batch_into_outcome(index, dest, outcome, sink)
                    },
                );
                self.observer.batch_into_result(result)
            }
            _ => {
                if dests.len() != inputs.len() {
                    return Err(symtn_dense::arity_mismatch(
                        "factorize_batch_into",
                        inputs.len(),
                        dests.len(),
                    ));
                }
                for (index, (input, dest)) in inputs.iter().zip(dests.iter_mut()).enumerate() {
                    let outcome = self.destination_one(engine, op, input, dest);
                    sink(index, dest, outcome)?;
                }
                Ok(())
            }
        }
    }

    fn solve_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        a: &[DenseRead<'_>],
        b: &[DenseRead<'_>],
        x: &mut [DenseWrite<'_>],
    ) -> Result<(), DenseError> {
        for ((a, b), x) in a.iter().zip(b).zip(x.iter_mut()) {
            let action = self.script.enter(Op::Solve)?;
            if let Some(reply) = self.observer.call(Call::Solve { a, b, x }) {
                reply?;
                continue;
            }
            if !matches!(action, Action::Forward) {
                return Err(solveless());
            }
            self.script.inner.solve_batch_into(
                engine,
                std::slice::from_ref(a),
                std::slice::from_ref(b),
                std::slice::from_mut(x),
            )?;
        }
        Ok(())
    }

    fn with_linalg_scope(
        &mut self,
        engine: &mut dyn Engine,
        body: &mut DenseLinalgScopeBody<'_>,
    ) -> Result<(), DenseError> {
        body(self, engine)?;
        let counts = self.script.counts;
        self.observer.scope_exit(counts)
    }
}

impl<O: Observer> ScriptedExecutor<O> {
    /// One input of the owned `Default` route.
    fn owned_one(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        input: &DenseRead<'_>,
    ) -> Reply {
        let entry = owned_op(op);
        self.script.enter(entry)?;
        if let Some(reply) = self.observer.call(Call::Read(entry, input)) {
            return reply;
        }
        let mut outputs = None;
        self.script.inner.factorize_batch(
            engine,
            op,
            std::slice::from_ref(input),
            &mut |_, outcome| {
                outputs = Some(outcome);
                Ok(())
            },
        )?;
        let outputs = outputs.expect("a one-input batch delivers its input")?;
        self.observer.outputs(entry, &outputs);
        Ok(outputs)
    }

    /// One input of the destination `Default` route: an observer reply is
    /// placed into the destination (an `Into` reply leaves it unwritten),
    /// otherwise the wrapped executor solves the input into it.
    fn destination_one(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        input: &DenseRead<'_>,
        dest: &mut FactorDest<'_>,
    ) -> Result<(), FactorFailure> {
        let entry = into_op(op);
        let action = self.script.enter(entry).map_err(FactorFailure::Solver)?;
        let reply = match entry {
            Op::Solve if !matches!(action, Action::Forward) => Some(Err(solveless())),
            Op::Solve => None,
            Op::QrInto => {
                let writes: Vec<&DenseWrite<'_>> = dest.outputs_mut().iter().flatten().collect();
                self.observer
                    .call(Call::Into(entry, input, &writes))
                    .map(|reply| reply.map(|_| Vec::new()))
            }
            _ => self.observer.call(Call::Read(entry, input)),
        };
        match reply {
            Some(Err(error)) => Err(FactorFailure::Solver(error)),
            Some(Ok(tensors)) if tensors.is_empty() => Ok(()),
            Some(Ok(tensors)) => place_reply(entry, &tensors, dest).map_err(FactorFailure::Output),
            None => {
                let mut outcome = None;
                self.script
                    .inner
                    .factorize_batch_into(
                        engine,
                        op,
                        std::slice::from_ref(input),
                        std::slice::from_mut(dest),
                        &mut |_, _, delivered| {
                            outcome = Some(delivered);
                            Ok(())
                        },
                    )
                    .map_err(FactorFailure::Solver)?;
                outcome.expect("a one-input batch delivers its input")
            }
        }
    }
}
