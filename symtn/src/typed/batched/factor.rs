//! The one body of every stacked factorization. An operation is one
//! [`StackOp`] value: it derives its output spaces and layouts, names its
//! kernel, and supplies the per-member checks; the body here owns the views,
//! the scratch, the batched solve, the failure rule and the copies.

use super::routes::Read;
use super::*;
use crate::engine_lease::StackFactorScratch;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::{ExecContext, ExecToken, EXEC};
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput, FactorGauge};
use symtn_matrixalgebra::seam::{
    factor_stack_into, require_finite_factor_input, FactorFamily, MemberBlock, Solved,
};

/// One factor of a stacked factorization: its members' space, and where each
/// solved block lands in a member's payload.
#[doc(hidden)]
pub struct StackOutput<R> {
    pub(in crate::typed) space: BoundDynamicFusionMapSpace<R>,
    pub(super) blocks: Vec<MemberBlock>,
    /// The `(offset, order)` of each block no solve writes: a compact
    /// identity, for a sector of the factor that the source has no block in.
    pub(super) identities: Vec<(usize, usize)>,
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
    /// How each solved block and its factors lie in a member.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) read: Read,
    pub(super) sources: Vec<MemberBlock>,
    /// The factors of the payload's scalar, in the kernel's output order.
    pub(in crate::typed) payload: Vec<StackOutput<R>>,
    /// The spectrum factor, if the kernel has one.
    pub(in crate::typed) real: Option<StackOutput<R>>,
}

/// The member-major payloads of a finished factorization, as
/// [`StackRoutes`] lists its outputs.
#[doc(hidden)]
pub struct StackPayloads<S, V> {
    pub(in crate::typed) payload: Vec<S>,
    pub(in crate::typed) real: Option<V>,
}

/// The factor stacks of a finished factorization, built as they are taken.
#[doc(hidden)]
pub struct StackFactors<'a, R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    S: FactorExec<R, D>,
{
    source: &'a StackedTensorMap<R, D, S>,
    payload: std::iter::Zip<std::vec::IntoIter<StackOutput<R>>, std::vec::IntoIter<S>>,
    real: Option<(StackOutput<R>, S::Spectrum)>,
}

impl<R, D, S> StackFactors<'_, R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    S: FactorExec<R, D>,
{
    /// The next factor of the payload's scalar, in the kernel's order.
    pub(super) fn payload(&mut self) -> Result<StackedTensorMap<R, D, S>, Error> {
        let (output, storage) = self.payload.next().ok_or_else(missing_factor)?;
        self.source.with_space(output.space, storage)
    }

    /// The spectrum factor.
    pub(super) fn real(&mut self) -> Result<StackedTensorMap<R, RealOf<D>, S::Spectrum>, Error> {
        let (output, storage) = self.real.take().ok_or_else(missing_factor)?;
        self.source.with_space(output.space, storage)
    }
}

pub(super) fn missing_factor() -> Error {
    internal_layout_error("a stacked factorization takes a factor its routes do not have")
}

/// A factorization as the stack body sees it.
#[doc(hidden)]
pub trait StackOp<R, D>: Sync
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// The method's name.
    const NAME: &'static str;
    /// The solver of each block and the gauge of its factors.
    const KERNEL: (DenseFactorization, FactorGauge);
    /// The family a refused input is reported as.
    const FAMILY: FactorFamily;
    /// The method's result on storage `S`.
    type Output<S: FactorExec<R, D>>;

    /// Admits the structure of a member over `source` and derives the
    /// routes.
    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error>;

    /// The content admission of one member, before any member is solved: its
    /// fault, or the error of the whole call. By default eager's finite-input
    /// rule; an operation that overrides it must still refuse every
    /// non-finite entry.
    fn admit(&self, member: &[D], _: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        require_finite_factor_input(member, Self::FAMILY)?;
        Ok(None)
    }

    /// The post-pass of the solved blocks, one call per block and member with
    /// the block's `[rows, cols]`: checks and reorders in place. `shapes`
    /// lists every block's extents, to size scratch once per call. By default
    /// a solved block is final.
    fn settle(
        &self,
        _: &[[usize; 2]],
    ) -> impl FnMut([usize; 2], &mut Solved<'_, D>) -> Result<(), MemberFault> + Send {
        |_, _: &mut Solved<'_, D>| Ok(())
    }

    /// The result from its factor stacks.
    fn finish<S: FactorExec<R, D>>(
        &self,
        factors: StackFactors<'_, R, D, S>,
    ) -> Result<Self::Output<S>, Error>;
}

/// A [`StackOp`] with a device body.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub trait CudaStackOp<R, D>: StackOp<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// The tolerance by which a device admits a whole stack of Hermitian
    /// members in place of [`StackOp::admit`], or `None` for the finite-input
    /// rule.
    fn hermitian_tol(&self) -> Option<HermitianTol> {
        None
    }
}

/// A storage whose stacks have the factorization `O`. Without an
/// implementation the method does not compile, and the error names `O`.
#[doc(hidden)]
pub trait StackFactorExec<R, D, O>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: StackOp<R, D>,
{
    /// The payloads of `op` on every member of `source`, whose structure
    /// `routes` admitted.
    fn factor_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Self, Self::Spectrum>, BatchError>;
}

impl<R, D, O> StackFactorExec<R, D, O> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    O: StackOp<R, D>,
{
    fn factor_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Self, Self::Spectrum>, BatchError> {
        factor_stack_host(engines, source, routes, op)
    }
}

#[cfg(feature = "cuda")]
impl<R, D, O> StackFactorExec<R, D, O> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + super::super::cuda_storage::CudaAdmission<R>,
    D: CudaFactorizationPayload,
    O: CudaStackOp<R, D>,
{
    fn factor_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Self, Self::Spectrum>, BatchError> {
        super::factor_cuda::factor_stack_cuda(engines, source, routes, op)
    }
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
    ) -> Result<O::Output<S>, BatchError>
    where
        S: StackFactorExec<R, D, O>,
    {
        let (routes, StackPayloads { payload, real }) = self.solve(cx, rows, cols, op)?;
        Ok(op.finish(StackFactors {
            source: self,
            payload: routes.payload.into_iter().zip(payload),
            real: routes.real.zip(real),
        })?)
    }

    /// The payloads [`Self::factor`] builds its result from, with their
    /// routes, for an operation that has more to do with them.
    #[allow(clippy::type_complexity)]
    pub(super) fn solve<O: StackOp<R, D>>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<(StackRoutes<R>, StackPayloads<S, S::Spectrum>), BatchError>
    where
        S: StackFactorExec<R, D, O>,
    {
        self.admit_split(O::NAME, rows, cols)?;
        let routes = op.routes(&self.space)?;
        let payloads = S::factor_stack(EXEC, &mut cx.engines(), self, &routes, op)?;
        Ok((routes, payloads))
    }

    /// Refuses leg roles of the method `name` other than the current split.
    /// Every solve checks it; a method calls it first where the error of the
    /// solve would come after another one or name another method.
    pub(super) fn admit_split(
        &self,
        name: &str,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<(), Error> {
        let nout = self.space.space().nout();
        if rows.iter().copied().eq(0..nout) && cols.iter().copied().eq(nout..self.rank()) {
            return Ok(());
        }
        Err(Error::InvalidArgument(format!(
            "a stacked {name} supports only the members' current split; \
             permute the members before pack"
        )))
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

    /// Copies `solved`, every member's `rows x cols` block `block` one after
    /// the other, to its place in each member.
    #[inline]
    fn write(&mut self, block: usize, [rows, cols]: [usize; 2], solved: &[T]) {
        let MemberBlock { offset, strides } = self.blocks[block];
        let len = rows * cols;
        if len == 0 {
            return;
        }
        for (member, solved) in solved.chunks_exact(len).enumerate() {
            let target = &mut self.data[member * self.member_len + offset..];
            if strides == [1, rows] {
                target[..len].copy_from_slice(solved);
                continue;
            }
            for (col, solved) in solved.chunks_exact(rows).enumerate() {
                let start = col * strides[1];
                for (row, &value) in solved.iter().enumerate() {
                    target[start + row * strides[0]] = value;
                }
            }
        }
    }
}

/// Writes the identity blocks of `output` into every member of `data`.
fn write_identities<R, D: FactorScalar>(output: &StackOutput<R>, data: &mut [D]) {
    if output.identities.is_empty() {
        return;
    }
    for member in data.chunks_exact_mut(output.member_len()) {
        for &(offset, order) in &output.identities {
            for value in member[offset..].iter_mut().step_by(order + 1).take(order) {
                *value = D::one();
            }
        }
    }
}

/// The Host body: the solver writes the engine's scratch, from which each
/// member's block is settled and copied into the outputs.
fn factor_stack_host<R, D, O>(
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

    let mut outputs = Vec::with_capacity(routes.shapes.len());
    for &shape in &routes.shapes {
        outputs.push(
            destination_outputs(O::KERNEL.0, shape)
                .map_err(OperationError::Dense)
                .map_err(Error::from)?,
        );
    }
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
    for (output, data) in routes.payload.iter().zip(&mut payload) {
        write_identities(output, data);
    }
    if routes.shapes.is_empty() {
        return Ok(StackPayloads { payload, real });
    }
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
                        let mut block = solved.member(member);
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
                                std::iter::once(block.member(0)),
                                |_, error| Err(error),
                            )?;
                        }
                        if let Err(fault) = settle(shapes[index], &mut block) {
                            faults.insert(at, (member, fault));
                        }
                    }
                    if !faults.is_empty() {
                        continue;
                    }
                    for ((out, solved), shape) in payload_out
                        .iter_mut()
                        .zip(&solved.payload)
                        .zip(solved.shapes)
                    {
                        out.write(index, shape, solved);
                    }
                    if let Some(out) = &mut real_out {
                        out.write(index, [solved.spectrum, 1], solved.real);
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
