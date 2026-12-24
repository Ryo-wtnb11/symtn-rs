//! The one body of every stacked factorization. An operation is one
//! [`StackOp`] value: it derives its output spaces and layouts, names its
//! kernel, and supplies the per-member checks; the body here owns the views,
//! the scratch, the batched solve, the failure rule and the copies.

use super::*;
use crate::engine_lease::StackFactorScratch;
use crate::typed::{ExecContext, EXEC};
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput, FactorGauge};
use symtn_matrixalgebra::seam::{factor_stack_into, MemberBlock, Solved};

/// One factor of a stacked factorization: its members' space, and where each
/// solved block lands in a member's payload.
#[doc(hidden)]
pub struct StackOutput<R> {
    pub(super) space: BoundDynamicFusionMapSpace<R>,
    pub(super) blocks: Vec<MemberBlock>,
}

impl<R> StackOutput<R> {
    /// The payload length of one member.
    pub(super) fn member_len(&self) -> usize {
        self.space.space().required_len()
    }
}

/// The data-independent part of a stacked factorization, derived from one
/// member's structure for either placement. `shapes`, `sources` and every
/// output's `blocks` list the solved coupled sectors in one order.
#[doc(hidden)]
pub struct StackRoutes<R> {
    /// One member's coupled-sector regions, for admission.
    pub(super) source_regions: Arc<[CoupledSectorRegion]>,
    /// The `[rows, cols]` each block is solved as.
    pub(super) shapes: Vec<[usize; 2]>,
    pub(super) sources: Vec<MemberBlock>,
    /// The factors of the payload's scalar, in the kernel's output order.
    pub(super) payload: Vec<StackOutput<R>>,
    /// The spectrum factor, if the kernel has one.
    pub(super) real: Option<StackOutput<R>>,
}

/// The member-major payloads of a finished factorization, as
/// [`StackRoutes`] lists its outputs.
#[doc(hidden)]
pub struct StackPayloads<S, V> {
    pub(super) payload: Vec<S>,
    pub(super) real: Option<V>,
}

/// The stack of the spectrum factor of an operation on storage `S`.
type SpectrumStack<R, D, S> = StackedTensorMap<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>;

/// The factor stacks of a finished factorization, taken one by one.
#[doc(hidden)]
pub struct StackFactors<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    S: FactorExec<R, D>,
{
    payload: std::vec::IntoIter<StackedTensorMap<R, D, S>>,
    real: Option<SpectrumStack<R, D, S>>,
}

impl<R, D, S> StackFactors<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    S: FactorExec<R, D>,
{
    /// The next factor of the payload's scalar, in the kernel's order.
    pub(super) fn payload(&mut self) -> Result<StackedTensorMap<R, D, S>, Error> {
        self.payload.next().ok_or_else(Self::missing)
    }

    /// The spectrum factor.
    pub(super) fn real(&mut self) -> Result<SpectrumStack<R, D, S>, Error> {
        self.real.take().ok_or_else(Self::missing)
    }

    fn missing() -> Error {
        internal_layout_error("a stacked factorization takes a factor its routes do not have")
    }
}

/// A factorization as the stack body sees it.
#[doc(hidden)]
pub trait StackOp<R, D>: Sync
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// The operation as an error names it, "a stacked `<method>`".
    const NAME: &'static str;
    /// The solver of each block and the gauge of its factors.
    const KERNEL: (DenseFactorization, FactorGauge);
    /// The method's result on storage `S`.
    type Output<S: FactorExec<R, D>>;

    /// Admits the structure of a member over `source` and derives the
    /// routes.
    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error>;

    /// The content admission of one member, before any member is solved: its
    /// fault, or the error of the whole call.
    fn admit(&self, member: &[D], routes: &StackRoutes<R>) -> Result<Option<MemberFault>, Error>;

    /// The post-pass of the solved blocks, one call per block and member with
    /// the block's `[rows, cols]`: checks and reorders in place. `shapes`
    /// lists every block's extents, to size scratch once per call.
    fn settle(
        &self,
        shapes: &[[usize; 2]],
    ) -> impl FnMut([usize; 2], &mut Solved<'_, D>) -> Result<(), MemberFault> + Send;

    /// The result from its factor stacks.
    fn finish<S: FactorExec<R, D>>(
        &self,
        factors: StackFactors<R, D, S>,
    ) -> Result<Self::Output<S>, Error>;

    /// The device body.
    #[cfg(feature = "cuda")]
    fn factor_cuda(
        &self,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, CudaStorage<D>>,
        routes: &StackRoutes<R>,
    ) -> Result<StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>, BatchError>
    where
        R::Mode: super::super::cuda_storage::CudaAdmission<R>,
        D: CudaFactorizationPayload;
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    S: FactorExec<R, D>,
{
    /// `op` of every member's matrix view `rows <- cols`, which must be the
    /// current split.
    pub(super) fn factor<O: StackOp<R, D>>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<O::Output<S>, BatchError> {
        let nout = self.space.space().nout();
        if !rows.iter().copied().eq(0..nout) || !cols.iter().copied().eq(nout..self.rank()) {
            return Err(Error::InvalidArgument(format!(
                "{} supports only the members' current split; \
                 permute the members before pack",
                O::NAME
            ))
            .into());
        }
        let routes = op.routes(&self.space)?;
        let StackPayloads { payload, real } =
            S::factor_stack(EXEC, &mut cx.engines(), self, &routes, op)?;
        let payload = routes
            .payload
            .into_iter()
            .zip(payload)
            .map(|(output, storage)| self.with_space(output.space, storage))
            .collect::<Result<Vec<_>, _>>()?;
        let real = routes
            .real
            .zip(real)
            .map(|(output, storage)| self.with_space(output.space, storage))
            .transpose()?;
        Ok(op.finish(StackFactors {
            payload: payload.into_iter(),
            real,
        })?)
    }
}

/// One output buffer of the Host body: `data` holds every member one after
/// the other, and the solved blocks land at `blocks` of each.
struct Landing<'a, T> {
    blocks: &'a [MemberBlock],
    member_len: usize,
    data: &'a mut [T],
}

impl<'a, T: Copy> Landing<'a, T> {
    fn new<R>(output: &'a StackOutput<R>, data: &'a mut [T]) -> Self {
        Self {
            blocks: &output.blocks,
            member_len: output.member_len(),
            data,
        }
    }

    /// Copies `solved`, columns of `rows` elements, to block `block` of
    /// member `member`.
    #[inline]
    fn write(&mut self, block: usize, member: usize, rows: usize, solved: &[T]) {
        let MemberBlock { offset, strides } = self.blocks[block];
        let target = &mut self.data[member * self.member_len + offset..];
        if strides == [1, rows] {
            target[..solved.len()].copy_from_slice(solved);
            return;
        }
        for (j, column) in solved.chunks_exact(rows.max(1)).enumerate() {
            for (i, &value) in column.iter().enumerate() {
                target[i * strides[0] + j * strides[1]] = value;
            }
        }
    }
}

/// The Host body: the solver writes the engine's scratch, from which each
/// member's block is settled and copied into the outputs.
pub(in crate::typed) fn factor_stack_host<R, D, O>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D>,
    routes: &StackRoutes<R>,
    op: &O,
) -> Result<StackPayloads<Vec<D>, Vec<RealOf<D>>>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: StackOp<R, D>,
{
    crate::typed::admit_host_engine(engines)?;
    let (members, len) = (source.members, source.member_len);
    let rejected = source
        .storage
        .chunks_exact(len.max(1))
        .enumerate()
        .filter_map(|(member, data)| {
            let fault = op.admit(data, routes).transpose()?;
            Some(fault.map(|fault| (member, fault)))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !rejected.is_empty() {
        return Err(BatchError::MemberRejected { members: rejected });
    }

    let outputs = routes
        .shapes
        .iter()
        .map(|&shape| destination_outputs(O::KERNEL.0, shape))
        .collect::<Result<Vec<_>, _>>()
        .map_err(OperationError::Dense)
        .map_err(Error::from)?;
    let mut scratch_lens = (0, 0);
    for output in outputs.iter().flatten().flatten() {
        match *output {
            DestinationOutput::Factor([rows, cols]) => scratch_lens.0 += rows * cols * members,
            DestinationOutput::Spectrum(len) => scratch_lens.1 += len * members,
        }
    }
    let mut payload: Vec<Vec<D>> = routes
        .payload
        .iter()
        .map(|output| symtn_tensors::zeroed_payload(output.member_len() * members))
        .collect();
    let mut real = routes
        .real
        .as_ref()
        .map(|output| symtn_tensors::zeroed_payload::<RealOf<D>>(output.member_len() * members));
    // The scope body is `Send`; the bound spaces are not, so it borrows only
    // the tables and the payloads.
    let mut payload_out: Vec<_> = routes
        .payload
        .iter()
        .zip(&mut payload)
        .map(|(output, data)| Landing::new(output, data))
        .collect();
    let mut real_out = routes
        .real
        .as_ref()
        .zip(real.as_mut())
        .map(|(output, data)| Landing::new(output, data));
    let storage = source.storage.as_slice();
    let (shapes, sources) = (routes.shapes.as_slice(), routes.sources.as_slice());
    let mut settle = op.settle(shapes);
    let mut dense = crate::engine_lease::lease_dense();
    let faults = StackFactorScratch::<D>::with_engine(
        crate::typed::host_engine(engines),
        scratch_lens,
        |engine, payload_slab, real_slab| {
            // One linear-algebra scope for the batch: eager opens one per
            // member.
            symtn_matrixalgebra::seam::in_linalg_scope(engine, dense.dense(), |dense, engine| {
                let mut failures = Vec::new();
                // One slab per block and output, first touched by the solving
                // lanes.
                let (mut payload, mut real) = (&mut *payload_slab, &mut *real_slab);
                factor_stack_into(
                    engine,
                    dense,
                    O::KERNEL,
                    storage,
                    (len, members),
                    shapes,
                    sources,
                    &outputs,
                    outputs
                        .iter()
                        .map(|outputs| Solved::cut(outputs, members, &mut payload, &mut real)),
                    |block, error| {
                        failures.push((block, error));
                        Ok(())
                    },
                )?;
                let mut failures = failures.into_iter().peekable();
                // In member order, one per member. As in eager, a member's
                // first failing block decides, so a member listed here is not
                // read in the later blocks.
                let mut faults: Vec<(usize, MemberFault)> = Vec::new();
                let (mut payload, mut real) = (payload_slab, real_slab);
                for (index, outputs) in outputs.iter().enumerate() {
                    let mut solved = Solved::cut(outputs, members, &mut payload, &mut real);
                    let failure = failures.next_if(|&(block, _)| block == index);
                    let resolve = failure.is_some();
                    // The solver's own failure is the operation's error, not a
                    // member fault. It names no member: with no member
                    // rejected yet it is final; otherwise a rejected member
                    // may have caused it, and the others are solved again one
                    // by one.
                    if let Some((_, error)) = failure
                        && faults.is_empty()
                    {
                        return Err(error);
                    }
                    for member in 0..members {
                        let Err(at) = faults.binary_search_by_key(&member, |fault| fault.0) else {
                            continue;
                        };
                        let mut block = solved.member(member, members);
                        if resolve {
                            let MemberBlock { offset, strides } = sources[index];
                            factor_stack_into(
                                engine,
                                dense,
                                O::KERNEL,
                                storage,
                                (len, 1),
                                &shapes[index..=index],
                                &[MemberBlock {
                                    offset: member * len + offset,
                                    strides,
                                }],
                                std::slice::from_ref(outputs),
                                std::iter::once(block.member(0, 1)),
                                |_, error| Err(error),
                            )?;
                        }
                        if let Err(fault) = settle(shapes[index], &mut block) {
                            faults.insert(at, (member, fault));
                            continue;
                        }
                        for ((out, solved), rows) in
                            payload_out.iter_mut().zip(&block.payload).zip(block.rows)
                        {
                            out.write(index, member, rows, solved);
                        }
                        if let Some(out) = &mut real_out {
                            out.write(index, member, block.real.len(), block.real);
                        }
                    }
                }
                Ok(faults)
            })
        },
    )
    .map_err(Error::from)?;
    if !faults.is_empty() {
        return Err(BatchError::MemberRejected { members: faults });
    }
    drop((payload_out, real_out));
    Ok(StackPayloads { payload, real })
}
