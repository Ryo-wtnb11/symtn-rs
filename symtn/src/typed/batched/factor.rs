//! The one body of every stacked factorization. An operation is one
//! [`StackOp`] value: it derives its output spaces and layouts, names its
//! kernel, and supplies the per-member checks; the body here owns the views,
//! the scratch, the batched solve, the failure rule and the copies.

use super::routes::{Read, RoutedOp};
use super::*;
use crate::engine_lease::StackFactorScratch;
use crate::typed::dispatch::{TypedTensorRootDispatch, TypedTensorTransformDispatch};
use crate::typed::{ExecContext, ExecToken, EXEC};
use symtn_dense::{destination_outputs, DenseFactorization, DestinationOutput, FactorGauge};
use symtn_matrixalgebra::seam::{
    factor_stack_into, require_finite_factor_input, FactorFamily, MemberBlock, Solved, StackSource,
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
    /// The factors, in the kernel's output order.
    pub(in crate::typed) payload: Vec<StackOutput<R>>,
    /// The spectrum factor, if the kernel has one.
    pub(in crate::typed) spectrum: Option<StackOutput<R>>,
}

/// The member-major payloads of a finished factorization, as
/// [`StackRoutes`] lists its outputs.
#[doc(hidden)]
pub struct StackPayloads<S, V> {
    pub(in crate::typed) payload: Vec<S>,
    pub(in crate::typed) spectrum: Option<V>,
}

/// The Host payloads of the operation `O` on a payload `D`.
type HostPayloads<R, D, O> =
    StackPayloads<Vec<<O as StackOp<R, D>>::Factor>, Vec<<O as StackOp<R, D>>::Spectrum>>;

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
    /// The family a non-finite input is refused as, or `None` for an
    /// operation that solves it.
    const FAMILY: Option<FactorFamily>;
    /// The scalar of the factors the solver writes.
    type Factor: FactorScalar;
    /// The scalar of the spectrum the solver writes.
    type Spectrum: FactorScalar;

    /// Admits the structure of a member over `source` and derives the
    /// routes.
    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error>;

    /// The content admission of one member, before any member is solved: its
    /// fault, or the error of the whole call. By default the finite-input
    /// rule; an operation overrides it to follow another rule of its eager
    /// form.
    fn admit(&self, member: &[D], _: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        if let Some(family) = Self::FAMILY {
            require_finite_factor_input(member, family)?;
        }
        Ok(None)
    }

    /// The tolerance to which every member must be Hermitian, by which a
    /// device admits a whole stack in place of [`Self::admit`], or `None` for
    /// the finite-input rule.
    fn hermitian_tol(&self) -> Option<HermitianTol> {
        None
    }

    /// The divisors `a` of an operation that solves `a x = b` for the blocks
    /// `b` of the source: per solved block its square matrix, in a stack of
    /// as many members.
    fn divisor(&self) -> Option<StackSource<'_, D>> {
        None
    }

    /// What an error of a solve or of [`Self::settle`] is: the fault of the
    /// member it was run for, or the error of the whole call. By default no
    /// member's fault.
    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        Err(error)
    }

    /// The post-pass of the solved blocks, one call per block and member:
    /// checks and reorders in place. `shapes`
    /// lists every block's extents, to size scratch once per call. By default
    /// a solved block is final.
    fn settle(
        &self,
        _: &[[usize; 2]],
    ) -> impl FnMut(&mut Solved<'_, Self::Factor, Self::Spectrum>) -> Result<(), OperationError> + Send
    {
        |_: &mut Solved<'_, Self::Factor, Self::Spectrum>| Ok(())
    }
}

/// A storage whose stacks have factorizations of factors in the payload's
/// scalar and a real spectrum. Every such `O` has a body on it: the bound
/// gates the storage alone, and a device refuses a kernel it does not have
/// with [`Error::UnsupportedOnDevice`].
#[doc(hidden)]
pub trait StackFactorExec<R, D, O>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: StackOp<R, D, Factor = D, Spectrum = RealOf<D>>,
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
    O: StackOp<R, D, Factor = D, Spectrum = RealOf<D>>,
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
    O: StackOp<R, D, Factor = D, Spectrum = RealOf<D>>,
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
    #[allow(clippy::type_complexity)]
    pub(super) fn factor<O>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<O::Output<Self, StackedTensorMap<R, RealOf<D>, S::Spectrum>>, BatchError>
    where
        O: RoutedOp,
        S: StackFactorExec<R, D, O>,
    {
        let solved = self.solve_blocks(cx, rows, cols, op)?;
        let (mut factors, spectrum) = self.stacks(solved)?;
        Ok(O::output(
            || factors.next().ok_or_else(missing_factor),
            || spectrum.ok_or_else(missing_factor),
        )?)
    }

    /// The payloads [`Self::factor`] builds its result from, with their
    /// routes, for an operation that has more to do with them.
    #[allow(clippy::type_complexity)]
    pub(super) fn solve_blocks<O>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<(StackRoutes<R>, StackPayloads<S, S::Spectrum>), BatchError>
    where
        O: StackOp<R, D, Factor = D, Spectrum = RealOf<D>>,
        S: StackFactorExec<R, D, O>,
    {
        let routes = self.routes(rows, cols, op)?;
        let payloads = S::factor_stack(EXEC, &mut cx.engines(), self, &routes, op)?;
        Ok((routes, payloads))
    }

    /// The factor stacks, in the kernel's output order, and the spectrum
    /// stack of a finished factorization of this one.
    #[allow(clippy::type_complexity)]
    pub(super) fn stacks<E, F, V, W>(
        &self,
        (routes, payloads): (StackRoutes<R>, StackPayloads<F, W>),
    ) -> Result<
        (
            std::vec::IntoIter<StackedTensorMap<R, E, F>>,
            Option<StackedTensorMap<R, V, W>>,
        ),
        Error,
    >
    where
        F: TensorStorage<E>,
        W: TensorStorage<V>,
    {
        let factors = routes.payload.into_iter().zip(payloads.payload);
        let factors = factors
            .map(|(output, storage)| self.with_space(output.space, storage))
            .collect::<Result<Vec<_>, _>>()?;
        let spectrum = routes.spectrum.zip(payloads.spectrum);
        let spectrum = spectrum
            .map(|(output, storage)| self.with_space(output.space, storage))
            .transpose()?;
        Ok((factors.into_iter(), spectrum))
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

    /// The routes of `op` on the matrix view `rows <- cols`.
    fn routes<O: StackOp<R, D>>(
        &self,
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<StackRoutes<R>, Error> {
        self.admit_split(O::NAME, rows, cols)?;
        op.routes(&self.space)
    }
}

impl<R, D> StackedTensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    /// [`Self::solve_blocks`] on the Host, whatever the scalars of `op`'s outputs.
    #[allow(clippy::type_complexity)]
    pub(super) fn solve_host<O: StackOp<R, D>>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<(StackRoutes<R>, HostPayloads<R, D, O>), BatchError> {
        let routes = self.routes(rows, cols, op)?;
        let payloads = factor_stack_host(&mut cx.engines(), self, &routes, op)?;
        Ok((routes, payloads))
    }

    /// The spectra of the values-only `op`, each value published by `publish`:
    /// one entry per coupled sector in label order, as eager lists them, with
    /// the members' values one after the other.
    pub(super) fn values<O: StackOp<R, D>, V: Send>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
        publish: impl Fn(O::Spectrum) -> V + Sync,
    ) -> Result<Vec<SectorSpectrum<R::Sector, V>>, BatchError> {
        let routes = self.routes(rows, cols, op)?;
        let mut solved = Vec::with_capacity(routes.shapes.len());
        solve_stack_host(&mut cx.engines(), self, &routes, op, |_, block| {
            solved.push(block.spectra.iter().map(|&value| publish(value)).collect());
        })?;
        let mut solved = solved.into_iter();
        let regions = routes.source_regions.iter();
        let raw = regions
            .map(|region| {
                let values = match region.range().is_empty() {
                    true => Vec::new(),
                    false => solved.next().ok_or_else(missing_factor)?,
                };
                let sector = region.coupled();
                Ok(symtn_matrixalgebra::SectorSpectrum { sector, values })
            })
            .collect::<Result<_, Error>>()?;
        let mut spectra = crate::typed::inspection::labelled_spectra(&self.space, raw)?;
        spectra.sort_by(|left, right| left.sector.cmp(&right.sector));
        Ok(spectra)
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

/// The Host body of an operation with factors: every block lands in the
/// member-major outputs.
fn factor_stack_host<R, D, O>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D>,
    routes: &StackRoutes<R>,
    op: &O,
) -> Result<HostPayloads<R, D, O>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: StackOp<R, D>,
{
    let members = source.members;
    let mut payload: Vec<Vec<O::Factor>> = routes
        .payload
        .iter()
        .map(|output| symtn_tensors::zeroed_payload(output.member_len() * members))
        .collect();
    let mut spectrum = routes
        .spectrum
        .as_ref()
        .map(|output| symtn_tensors::zeroed_payload(output.member_len() * members));
    for (output, data) in routes.payload.iter().zip(&mut payload) {
        write_identities(output, data);
    }
    // The body borrows only the tables and the payloads: it is `Send`, the
    // bound spaces are not.
    let mut factors_out: Vec<_> = routes
        .payload
        .iter()
        .zip(&mut payload)
        .map(|(output, data)| Landing::new(output, data))
        .collect();
    let mut spectrum_out = routes
        .spectrum
        .as_ref()
        .zip(spectrum.as_mut())
        .map(|(output, data)| Landing::new(output, data));
    solve_stack_host(engines, source, routes, op, |block, solved| {
        for ((out, factor), shape) in factors_out
            .iter_mut()
            .zip(&solved.payload)
            .zip(solved.shapes)
        {
            out.write(block, shape, factor);
        }
        if let Some(out) = &mut spectrum_out {
            out.write(block, [solved.spectrum, 1], solved.spectra);
        }
    })?;
    drop((factors_out, spectrum_out));
    Ok(StackPayloads { payload, spectrum })
}

/// The one Host solve: every member is admitted, the solver writes the
/// engine's scratch, and each member's block is settled there. `land` takes
/// the solved blocks in order, each of all members; after a failure what it
/// took is void.
fn solve_stack_host<R, D, O>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D>,
    routes: &StackRoutes<R>,
    op: &O,
    mut land: impl FnMut(usize, &Solved<'_, O::Factor, O::Spectrum>) + Send,
) -> Result<(), BatchError>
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

    if routes.shapes.is_empty() {
        return Ok(());
    }

    let outputs: Vec<_> = routes
        .shapes
        .iter()
        .map(|&shape| destination_outputs(O::KERNEL.0, shape))
        .collect();
    let mut scratch_lens = (0, 0);
    for output in outputs.iter().flatten().flatten() {
        match *output {
            DestinationOutput::Factor([rows, cols]) => scratch_lens.0 += rows * cols * members,
            DestinationOutput::Spectrum(len) => scratch_lens.1 += len * members,
        }
    }
    // The scope body is `Send`; the bound spaces are not, so it borrows only
    // the tables.
    let shapes = routes.shapes.as_slice();
    let source = StackSource {
        storage: source.storage.as_slice(),
        member_len: len,
        blocks: &routes.sources,
    };
    let divisor = op.divisor();
    let mut settle = op.settle(shapes);
    let mut dense = crate::engine_lease::lease_dense();
    let faults = StackFactorScratch::<O::Factor, O::Spectrum>::with_engine(
        crate::typed::host_engine(engines),
        scratch_lens,
        |engine, payload_slab, spectra_slab| {
            // One linear-algebra scope for the batch: eager opens one per
            // member.
            symtn_matrixalgebra::seam::in_linalg_scope(engine, dense.dense(), |dense, engine| {
                let mut failures = Vec::new();
                // One slab per block and output, first touched by the solving
                // lanes.
                let (mut payload, mut spectra) = (&mut *payload_slab, &mut *spectra_slab);
                factor_stack_into(
                    engine,
                    dense,
                    O::KERNEL,
                    members,
                    source,
                    divisor,
                    shapes,
                    &outputs,
                    outputs
                        .iter()
                        .map(|outputs| Solved::cut(outputs, members, &mut payload, &mut spectra)),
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
                let (mut payload, mut spectra) = (payload_slab, spectra_slab);
                for (index, outputs) in outputs.iter().enumerate() {
                    let mut solved = Solved::cut(outputs, members, &mut payload, &mut spectra);
                    let failure = failures.next_if(|&(block, _)| block == index);
                    let resolve = failure.is_some();
                    // A failure names no member. One that is no member's
                    // fault is final with no member rejected yet; otherwise
                    // a rejected member may have caused it. In every other
                    // case the members are solved again one by one.
                    if let Some((_, error)) = failure
                        && faults.is_empty()
                    {
                        op.failure(error)?;
                    }
                    for member in 0..members {
                        let Err(at) = faults.binary_search_by_key(&member, |fault| fault.0) else {
                            continue;
                        };
                        let mut block = solved.member(member);
                        let mut fault = None;
                        if resolve {
                            factor_stack_into(
                                engine,
                                dense,
                                O::KERNEL,
                                1,
                                source.at(member, index),
                                divisor.map(|divisor| divisor.at(member, index)),
                                &shapes[index..=index],
                                std::slice::from_ref(outputs),
                                std::iter::once(block.member(0)),
                                |_, error| {
                                    fault = Some(op.failure(error)?);
                                    Ok(())
                                },
                            )?;
                        }
                        if fault.is_none()
                            && let Err(error) = settle(&mut block)
                        {
                            fault = Some(op.failure(error)?);
                        }
                        faults.splice(at..at, fault.map(|fault| (member, fault)));
                    }
                    if faults.is_empty() {
                        land(index, &solved);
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
    Ok(())
}
