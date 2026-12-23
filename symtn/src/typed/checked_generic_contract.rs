use super::*;

/// The per-mode part of the one trace body: [`symtn_tensors`]'s staging and
/// resident lookup for the mode, and the mode's map of a storage kernel's
/// error. The provided methods are the body itself, which each mode's
/// [`TypedTensorTraceDispatch`] forwards to.
trait TraceStaging<R: TypedSectorAdmission>: TypedTensorModeDispatch<R> {
    fn trace_exec_error(error: TransformExecError) -> Self::FacadeError;

    /// The compiled trace resident for `axes` of `source` onto `target`.
    #[cfg(feature = "autodiff")]
    fn resident_trace(
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        target: &BoundDynamicFusionMapSpace<R>,
    ) -> Option<symtn_tensors::TensorTraceFusionStructure<f64>>;

    /// Stage `axes` of `space`, compile, run `kernel` (given `read`'s answer
    /// for a single-scalar destination), commit.
    fn stage_trace<D, T>(
        space: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            usize,
        ) -> Result<T, TransformExecError>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, T), Self::FacadeError>;

    /// Stage `axes` of `source` against `destination`, compile, `admit`, run
    /// `kernel`, commit.
    #[allow(clippy::too_many_arguments)]
    fn stage_trace_into<D, X, T>(
        source: &BoundDynamicFusionMapSpace<R>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &symtn_tensors::DynamicFusionMapSpace,
        admit: impl FnOnce() -> Result<X, Error>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            X,
        ) -> Result<T, TransformExecError>,
    ) -> Result<T, Self::FacadeError>;

    /// [`TypedTensorTraceDispatch::trace`].
    fn trace_owned_body<D: TensorScalar, S: TraceExec<R, D>>(
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Self::FacadeError> {
        Self::stage_trace(
            &source.storage_body().space,
            axes,
            dst_nout,
            read,
            |structure, compact, nout| {
                S::trace_owned(
                    engines,
                    EXEC,
                    structure,
                    nout,
                    compact,
                    source,
                    D::from_real(1.0),
                )
            },
        )
    }

    /// [`TypedTensorTraceDispatch::trace_into`].
    #[allow(clippy::too_many_arguments)]
    fn trace_into_body<D: TensorScalar, S: TraceExec<R, D>>(
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Self::FacadeError> {
        let destination_space = destination.logical_space().space().clone();
        Self::stage_trace_into(
            &source.storage_body().space,
            read,
            axes,
            dst_nout,
            &destination_space,
            || destination_storage_mut(destination),
            |structure, compact, destination| {
                S::trace_into(
                    engines,
                    EXEC,
                    structure,
                    compact,
                    source,
                    destination,
                    alpha,
                    beta,
                )
            },
        )
    }

    /// [`TypedTensorTraceDispatch::traced_space`].
    #[cfg(feature = "autodiff")]
    fn traced_space_body<D>(
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        Self::stage_trace(source, axes, dst_nout, |_| None::<D>, |_, _, _| Ok(()))
            .map(|(space, ())| space)
    }

    /// [`TypedTensorTraceDispatch::trace_payload`].
    #[cfg(feature = "autodiff")]
    fn trace_payload_body<D: TensorScalar>(
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<Vec<D>, Self::FacadeError> {
        let kernel = |engines: &mut Engines<'_>, structure: &_, nout| {
            host_trace_owned(engines, structure, nout, source, payload, D::from_real(1.0))
        };
        if let Some(structure) = Self::resident_trace(source, axes, target) {
            return kernel(engines, &structure, dst_nout).map_err(Self::trace_exec_error);
        }
        #[cfg(test)]
        super::probe::hit(super::probe::Event::TraceStaged);
        Self::stage_trace_into(
            source,
            |_| None::<D>,
            axes,
            dst_nout,
            target.space(),
            || Ok(()),
            |structure, _, ()| kernel(engines, structure, dst_nout),
        )
    }
}

impl<R> TraceStaging<R> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra,
{
    fn trace_exec_error(error: TransformExecError) -> Error {
        Error::from(error)
    }

    #[cfg(feature = "autodiff")]
    fn resident_trace(
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        target: &BoundDynamicFusionMapSpace<R>,
    ) -> Option<symtn_tensors::TensorTraceFusionStructure<f64>> {
        symtn_tensors::resident_trace_multiplicity_free(source, axes, target)
    }

    fn stage_trace<D, T>(
        space: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            usize,
        ) -> Result<T, TransformExecError>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error> {
        let stage = symtn_tensors::tensortrace_stage_multiplicity_free(space, axes, dst_nout)?;
        symtn_tensors::tensortrace_multiplicity_free_with(
            stage,
            read,
            |structure, compact, nout| {
                kernel(structure, compact, nout)
                    .map_err(<Self as TraceStaging<R>>::trace_exec_error)
            },
        )
    }

    fn stage_trace_into<D, X, T>(
        source: &BoundDynamicFusionMapSpace<R>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &symtn_tensors::DynamicFusionMapSpace,
        admit: impl FnOnce() -> Result<X, Error>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            X,
        ) -> Result<T, TransformExecError>,
    ) -> Result<T, Error> {
        symtn_tensors::tensortrace_into_multiplicity_free_with(
            source,
            read,
            axes,
            dst_nout,
            destination,
            admit,
            |structure, compact, admitted| {
                kernel(structure, compact, admitted)
                    .map_err(<Self as TraceStaging<R>>::trace_exec_error)
            },
        )
    }
}

impl<R> TraceStaging<R> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
{
    fn trace_exec_error(error: TransformExecError) -> Self::FacadeError {
        checked_generic_exec_error(error)
    }

    #[cfg(feature = "autodiff")]
    fn resident_trace(
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        target: &BoundDynamicFusionMapSpace<R>,
    ) -> Option<symtn_tensors::TensorTraceFusionStructure<f64>> {
        symtn_tensors::resident_trace_checked_generic(source, axes, target)
    }

    fn stage_trace<D, T>(
        space: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            usize,
        ) -> Result<T, TransformExecError>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, T), Self::FacadeError> {
        let stage = symtn_tensors::tensortrace_stage_checked_generic(space, axes, dst_nout)?;
        symtn_tensors::tensortrace_checked_generic_with(stage, read, |structure, compact, nout| {
            kernel(structure, compact, nout).map_err(<Self as TraceStaging<R>>::trace_exec_error)
        })
    }

    fn stage_trace_into<D, X, T>(
        source: &BoundDynamicFusionMapSpace<R>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &symtn_tensors::DynamicFusionMapSpace,
        admit: impl FnOnce() -> Result<X, Error>,
        kernel: impl FnOnce(
            &symtn_tensors::TensorTraceFusionStructure<f64>,
            Option<D>,
            X,
        ) -> Result<T, TransformExecError>,
    ) -> Result<T, Self::FacadeError> {
        symtn_tensors::tensortrace_into_checked_generic_with(
            source,
            read,
            axes,
            dst_nout,
            destination,
            || admit().map_err(Self::FacadeError::from),
            |structure, compact, admitted| {
                kernel(structure, compact, admitted)
                    .map_err(<Self as TraceStaging<R>>::trace_exec_error)
            },
        )
    }
}

impl<R, D> TypedTensorTraceDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
{
    fn trace<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        Self::trace_owned_body(engines, source, read, axes, dst_nout)
    }

    fn trace_into<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        Self::trace_into_body(
            engines,
            source,
            read,
            axes,
            dst_nout,
            destination,
            alpha,
            beta,
        )
    }

    #[cfg(feature = "autodiff")]
    fn traced_space(
        _: ExecToken,
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        Self::traced_space_body::<D>(source, axes, dst_nout)
    }

    #[cfg(feature = "autodiff")]
    fn trace_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<Vec<D>, Error> {
        Self::trace_payload_body(engines, source, target, payload, axes, dst_nout)
    }
}

impl<R, D> TypedTensorTraceDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar + symtn_tensors::RecouplingCoefficientAction<f64>,
{
    fn trace<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Self::FacadeError> {
        Self::trace_owned_body(engines, source, read, axes, dst_nout)
    }

    fn trace_into<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        read: impl FnOnce(&symtn_tensors::TensorTraceFusionStructure<f64>) -> Option<D>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Self::FacadeError> {
        Self::trace_into_body(
            engines,
            source,
            read,
            axes,
            dst_nout,
            destination,
            alpha,
            beta,
        )
    }

    #[cfg(feature = "autodiff")]
    fn traced_space(
        _: ExecToken,
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        Self::traced_space_body::<D>(source, axes, dst_nout)
    }

    #[cfg(feature = "autodiff")]
    fn trace_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<Vec<D>, Self::FacadeError> {
        Self::trace_payload_body(engines, source, target, payload, axes, dst_nout)
    }
}

/// The storage kernels of the one `trace_pairs` / `trace_pairs_into` body:
/// admission, staging, the compile, the destination checks and the commit
/// are shared; a kernel only replays the compiled terms on its storage.
///
/// `compact` is the compact arm's answer for a single-scalar destination
/// (a compact spectrum traced over its only pair, read through
/// [`TypedStorage::as_host`]); it is always `None` on a storage without
/// compact data.
#[doc(hidden)]
pub trait TraceExec<R, D>: ElementwiseExec<R, D> {
    /// `alpha · trace(source)` into a fresh payload of `structure`'s destination
    /// (`dst_nout` its codomain rank), reading `source`'s stored payload (a
    /// lazy adjoint's parent).
    fn trace_owned(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
        dst_nout: usize,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError>;

    /// `destination = alpha · trace(source) + beta · destination` into a
    /// destination that passed every admission check, with TensorKit's
    /// `beta` pass over every destination layout first.
    #[allow(clippy::too_many_arguments)]
    fn trace_into(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>;

    /// The owned trace of a storage that records it to run later (tracked)
    /// instead of replaying it now, given the `axes` and destination
    /// codomain rank `dst_nout` of a validated, non-empty pair list; `None`
    /// for every other storage, whose payload the mode's trace replays.
    #[cfg(feature = "autodiff")]
    fn record_trace(
        _engines: &mut Engines<'_>,
        _: ExecToken,
        _source: &TensorMap<R, D, Self>,
        _axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        _dst_nout: usize,
    ) -> Option<Result<TensorMap<R, D, Self>, FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedTensorTraceDispatch<R, D>,
        D: TensorScalar,
    {
        None
    }
}

/// The Host kernels: the strided partial-trace replay inside the Runtime's
/// Host pool, where a compact source other than the scalar arm is
/// materialized.
impl<R, D: TensorScalar> TraceExec<R, D> for Vec<D> {
    fn trace_owned(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
        dst_nout: usize,
        compact: Option<D>,
        source: &TensorMap<R, D>,
        alpha: D,
    ) -> Result<Self, TransformExecError> {
        if let Some(value) = compact {
            return Ok(vec![value * alpha]);
        }
        let body = source.storage_body();
        host_trace_owned(
            engines,
            structure,
            dst_nout,
            &body.space,
            &body.materialized_dense_data(),
            alpha,
        )
    }

    fn trace_into(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
        compact: Option<D>,
        source: &TensorMap<R, D>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError> {
        if let (Some(value), [slot]) = (compact, destination.as_mut_slice()) {
            *slot = if beta == D::zero() {
                value * alpha
            } else {
                value * alpha + beta * *slot
            };
            return Ok(());
        }
        let body = source.storage_body();
        let mut trace = |exec: symtn_operations::host_pool::Exec<'_>| {
            symtn_tensors::tensortrace_fusion_structure_into_host(
                exec,
                structure,
                destination,
                body.space.space().structure(),
                &body.materialized_dense_data(),
                alpha,
                beta,
            )
        };
        // Why a token only at `beta = 0`: the destination's zero fill (a copy
        // plan) is the one step that can fork; the `beta` scale and the
        // traced adds run on the calling thread.
        if beta.is_zero() {
            symtn_operations::host_pool::region(
                crate::typed::host_engine(engines),
                symtn_operations::host_pool::HostPoolSite::Strided,
                trace,
            )?
        } else {
            symtn_operations::host_pool::admit(crate::typed::host_engine(engines))?;
            trace(symtn_operations::host_pool::Exec::serial())
        }
        .map_err(TransformExecError::Replay)
    }
}

/// The Host trace kernel on a borrowed payload stored on `source`:
/// `alpha · trace(data)` into a fresh payload of `structure`'s destination
/// (`dst_nout` its codomain rank), inside the Runtime's Host pool.
fn host_trace_owned<R, D: TensorScalar>(
    engines: &mut Engines<'_>,
    structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
    dst_nout: usize,
    source: &BoundDynamicFusionMapSpace<R>,
    data: &[D],
    alpha: D,
) -> Result<Vec<D>, TransformExecError> {
    symtn_operations::host_pool::region(
        crate::typed::host_engine(engines),
        symtn_operations::host_pool::HostPoolSite::Strided,
        |exec| {
            symtn_tensors::tensortrace_fusion_structure_owned_host(
                exec,
                structure,
                dst_nout,
                source.space().structure(),
                data,
                alpha,
            )
        },
    )?
    .map_err(TransformExecError::Replay)
}

/// The axis lists a validated `trace_pairs` pair list stands for.
pub(super) struct TracePairAxes {
    pub(super) output_axes: Vec<usize>,
    pub(super) destination_codomain_rank: usize,
    pub(super) trace_lhs: Vec<usize>,
    pub(super) trace_rhs: Vec<usize>,
}

/// Validates a `trace_pairs` pair list and derives the untraced output axes in
/// order; `None` for an empty list, whose trace is a clone. Shared by every
/// storage so the Host and device reject a malformed list with one message.
///
/// Why this validation is kept rather than left to the seam: `seen` is not a
/// check, it is the derivation of `output_axes` — the seam cannot supply it,
/// and a malformed list would otherwise produce a silently wrong output order
/// rather than an error. Same precedent as `braid`'s levels pre-check.
pub(super) fn trace_pair_axes(
    rank: usize,
    codomain_rank: usize,
    pairs: &[(usize, usize)],
) -> Result<Option<TracePairAxes>, Error> {
    let mut seen = symtn_core::axes::AxisMask::new(rank);
    for &(lhs, rhs) in pairs {
        if seen.insert(lhs).and_then(|()| seen.insert(rhs)).is_err() {
            // The traced axes are an axis subset, reported as every other
            // subset misuse, with the pairs flattened in order.
            return Err(symtn_tensors::OperationError::InvalidAxisSet {
                tensor: "trace pairs",
                axes: pairs.iter().flat_map(|&(lhs, rhs)| [lhs, rhs]).collect(),
                rank,
            }
            .into());
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    // The pairs are validated distinct, so exactly `rank - 2·pairs` axes stay
    // open; the complement iterator carries no size hint.
    let mut output_axes = Vec::with_capacity(rank - 2 * pairs.len());
    output_axes.extend(seen.complement());
    let destination_codomain_rank = output_axes
        .iter()
        .filter(|&&axis| axis < codomain_rank)
        .count();
    Ok(Some(TracePairAxes {
        output_axes,
        destination_codomain_rank,
        trace_lhs: pairs.iter().map(|&(lhs, _)| lhs).collect(),
        trace_rhs: pairs.iter().map(|&(_, rhs)| rhs).collect(),
    }))
}

/// A trace's source in storage orientation: an owned body as it is, or a
/// lazy adjoint's parent with the pair axes mapped onto the parent's legs
/// and the source conjugated. Shared by every trace entry point and
/// placement, so they lower an adjoint identically.
pub(super) struct TraceSource<'t, R, D, S> {
    pub(super) body: &'t Arc<TypedTensorBody<R, D, S>>,
    pub(super) axes: TracePairAxes,
    pub(super) conjugate: bool,
}

impl<R, D, S> TraceSource<'_, R, D, S> {
    pub(super) fn spec(&self) -> symtn_tensors::TensorTraceAxisSpec<'_> {
        symtn_tensors::TensorTraceAxisSpec::new_with_conjugation(
            &self.axes.output_axes,
            &self.axes.trace_lhs,
            &self.axes.trace_rhs,
            self.conjugate,
        )
    }
}

/// Gates the provider's braiding, validates `pairs` and lowers `tensor` to
/// its trace source; `None` for an empty list.
///
/// The braiding gate comes first, as in TensorKit `trace_permute!`, which
/// rejects a non-symmetric braiding before it looks at the indices, even for
/// an empty trace.
pub(super) fn trace_source<'t, R, D, S>(
    tensor: &'t TensorMap<R, D, S>,
    braiding: symtn_core::BraidingStyleKind,
    pairs: &[(usize, usize)],
) -> Result<Option<TraceSource<'t, R, D, S>>, Error>
where
    R: TypedSectorAdmission,
{
    symtn_tensors::admit_braiding(symtn_tensors::BraidingOp::Trace, braiding)?;
    let Some(mut axes) = trace_pair_axes(tensor.rank(), tensor.codomain_rank(), pairs)? else {
        return Ok(None);
    };
    Ok(Some(match &tensor.repr {
        TypedTensorRepr::Owned(body) => TraceSource {
            body,
            axes,
            conjugate: false,
        },
        TypedTensorRepr::Adjoint(view) => {
            let parent = view.parent.space.space();
            let (nout, nin) = (parent.nout(), parent.nin());
            for list in [
                &mut axes.output_axes,
                &mut axes.trace_lhs,
                &mut axes.trace_rhs,
            ] {
                *list = logical_adjoint_axes_to_parent(nout, nin, list);
            }
            TraceSource {
                body: &view.parent,
                axes,
                conjugate: true,
            }
        }
    }))
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorTraceDispatch<R, D>,
    D: TensorScalar,
    S: TraceExec<R, D>,
{
    /// Traces mutually dual axis pairs and returns the tensor on the remaining
    /// legs, preserving their order and codomain/domain side.
    ///
    /// Each pair uses flat zero-based axes with codomain axes first. Every axis
    /// must be in range and appear at most once; past the braiding gate,
    /// `pairs.is_empty()` returns a clone. This is the categorical contraction trace, so provider pivotal
    /// coefficients and fermionic twists are included. It can therefore be a
    /// supertrace and need not equal [`Self::tr`].
    ///
    /// Checked Generic requires [`crate::sector::CheckedGenericPivotal`] and
    /// admits the output with the source's exact provider `Arc`. Lazy
    /// adjoints are read through their parent without materializing.
    ///
    /// # Complexity
    ///
    /// Dense storage runs the partial-trace engine over the whole payload. A
    /// compact spectrum traced over its only pair reduces the stored spectrum
    /// in `O(Σ_c k_c)` without materializing, in both admission modes: the destination is the empty tree, so each source block
    /// contributes its compiled trace coefficient times its spectrum sum —
    /// the coefficients the dense route replays, equal to it within dtype
    /// tolerance. Other compact cases materialize inside the runtime's Host
    /// pool.
    ///
    /// # Errors
    ///
    /// In TensorKit `trace_permute!`'s order:
    /// `UnsupportedContractionBraiding { operation: BraidingOp::Trace, .. }`
    /// for a non-symmetric braiding (even with an empty `pairs`), then
    /// [`Error::Operation`] with `InvalidAxisSet { tensor: "trace pairs" }`
    /// for an out-of-range or repeated axis, then `SpaceMismatch` for legs
    /// that are not mutually dual, in both admission modes. Trace execution failures return their
    /// corresponding [`Error`] variant. If required pivotal data is unavailable, the original
    /// provider error is available as the source. On CUDA storage,
    /// [`Error::PlacementMismatch`] last. A failed trace returns no output
    /// tensor.
    ///
    /// # CUDA storage
    ///
    /// The same body, compile and terms: the device only replays them, one
    /// contraction per term, reading the source block through one merged
    /// diagonal axis per pair (extent `t_k`, stride `s_lhs + s_rhs`; pairs are
    /// never merged with each other) against the coefficient repeated (the
    /// context ones template for a unit coefficient, the scaled template
    /// otherwise), so each traced element is scaled before the sum as on the
    /// Host, accumulated (`beta = 1`) into the zero-initialised output, so a
    /// destination block with several producers receives their sum. A lazy
    /// adjoint traces its parent with the Host's parent axes and a conjugated
    /// read.
    ///
    /// A call allocates its output zeroed on the device (one device
    /// allocation of `required_len * size_of::<D>()` bytes, a memset, no H2D)
    /// and sizes the call's ones and scaled templates to the largest
    /// traced extent `prod t_k` (one upload each); it downloads nothing.
    /// cuTENSOR plans are cached by the engine's own fixed-size plan cache.
    /// One submission per term with a non-zero coefficient, plus one device
    /// refill of the scaled template per distinct non-unit coefficient; FLOPs
    /// are the Host's `sum_terms |out| * prod t_k` multiply-adds.
    ///
    /// Device and Host agree to dtype tolerance, never bitwise: the sum order
    /// is cuTENSOR's. Both scale each traced element by `alpha * c` before
    /// the sum and skip a zero coefficient, as TensorKit's `_trace_permute!`
    /// and TensorOperations' `tensortrace!` do. A rejected call
    /// leaves the device and the Runtime unchanged.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let id: TensorMap<_, f64> = TensorMap::isomorphism(engine, &runtime, [&v], [&v])?;
    /// assert_eq!(id.trace_pairs(engine, &[(0, 1)])?.scalar(engine)?, 2.0);
    /// # Ok::<(), symtn::typed::Error>(())
    /// ```
    pub fn trace_pairs(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        pairs: &[(usize, usize)],
    ) -> Result<Self, FacadeError<R>> {
        let engines = &mut cx.engines();
        self.trace_pairs_impl(engines, pairs)
    }

    fn trace_pairs_impl(
        &self,
        engines: &mut Engines<'_>,
        pairs: &[(usize, usize)],
    ) -> Result<Self, FacadeError<R>> {
        let braiding = <R::Mode as TypedTensorModeDispatch<R>>::braiding_style(EXEC, self.rule());
        let Some(source) = trace_source(self, braiding, pairs)? else {
            return Ok(self.clone());
        };
        #[cfg(feature = "autodiff")]
        if let Some(recorded) = S::record_trace(
            engines,
            EXEC,
            self,
            source.spec(),
            source.axes.destination_codomain_rank,
        ) {
            return recorded;
        }
        let (space, data) = <R::Mode as TypedTensorTraceDispatch<R, D>>::trace(
            EXEC,
            engines,
            self,
            |structure| self.compact_full_trace(structure),
            source.spec(),
            source.axes.destination_codomain_rank,
        )?;
        Ok(self.published(space, data))
    }

    /// `destination = alpha * self.trace_pairs(pairs) + beta * destination`,
    /// TensorKit `tensortrace!(C, A, p, q, false, α, β)`, in every admission
    /// mode that has [`Self::trace_pairs`].
    ///
    /// TensorKit's `_trace_permute!` order: every destination layout becomes
    /// `beta * destination` first (a strong zero for `beta = 0`, which never
    /// reads the destination; nothing for `beta = 1`), then every trace term
    /// adds `alpha * coefficient * trace(block)`. That `beta` pass is the
    /// reference's own: several source blocks feed one destination block, so
    /// no single term's write can carry it. Past the braiding gate, an empty
    /// `pairs` is exactly [`Self::axpby_into`], with its rules and errors.
    ///
    /// It admits exactly the sources [`Self::trace_pairs`] admits, through
    /// the same staging and compiled terms: a lazy adjoint is read through
    /// its parent, and a compact (diagonal) source traced over its only pair
    /// writes `alpha` times its spectrum's compiled trace without
    /// materializing (`O(Σ_c k_c)`).
    ///
    /// On CUDA storage the `beta` pass is a zero-source region move per
    /// destination layout (zeros for `beta = 0`, nothing for `beta = 1`),
    /// then every term accumulates as in [`Self::trace_pairs`].
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`], [`Error::RuleMismatch`];
    /// [`crate::typed::OperationError::UnsupportedContractionBraiding`] for a
    /// non-symmetric braiding, even with an empty `pairs`; the pair-list errors
    /// of [`Self::trace_pairs`]; [`Error::UnsupportedDestination`] for a
    /// lazy-adjoint or compact diagonal destination, and
    /// [`Error::DestinationShared`] for one that aliases the source's storage
    /// (a lazy adjoint's parent included); then, in TensorKit
    /// `trace_permute!`'s order, the staging errors of [`Self::trace_pairs`]
    /// (checked Generic: provider and preflight errors), `SpaceMismatch` for
    /// a destination whose HomSpace is not the result's, the duality error of
    /// [`Self::trace_pairs`], and `SpaceMismatch` for a destination whose
    /// layout is not the result's; then [`Error::DestinationShared`]; on CUDA storage,
    /// [`Error::PlacementMismatch`] last.
    ///
    /// # Failure
    ///
    /// A validation or capability error leaves `destination` bit-identical:
    /// every check completes before the first write, and a checked trace
    /// publishes its staged layout and coefficients only after the write
    /// succeeds. On failure after validation (a backend or other execution
    /// error) the destination's contents are unspecified, while its space and
    /// block structure stay intact.
    pub fn trace_pairs_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        pairs: &[(usize, usize)],
        destination: Dest<'_, Self, D>,
    ) -> Result<(), FacadeError<R>> {
        let (destination, alpha, beta) = destination.into_parts();
        let engines = &mut cx.engines();
        self.trace_pairs_into_impl(engines, pairs, destination, alpha, beta)
    }

    fn trace_pairs_into_impl(
        &self,
        engines: &mut Engines<'_>,
        pairs: &[(usize, usize)],
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), FacadeError<R>> {
        if !self.runtime.same_runtime(&destination.runtime) {
            return Err(Error::RuntimeMismatch.into());
        }
        // The held admitted identities: provider-free, and the provider's
        // own.
        if self.logical_space().space().rule_identity()
            != destination.logical_space().space().rule_identity()
        {
            return Err(Error::RuleMismatch.into());
        }
        let braiding = <R::Mode as TypedTensorModeDispatch<R>>::braiding_style(EXEC, self.rule());
        let Some(source) = trace_source(self, braiding, pairs)? else {
            return Ok(axpby_into_checked(engines, self, destination, alpha, beta)?);
        };
        // Why the storage body: a lazy adjoint is read through its parent.
        destination_precheck(destination, &source.body.data)?;
        <R::Mode as TypedTensorTraceDispatch<R, D>>::trace_into(
            EXEC,
            engines,
            self,
            |structure| self.compact_full_trace(structure),
            source.spec(),
            source.axes.destination_codomain_rank,
            destination,
            alpha,
            beta,
        )
    }

    /// The compact arm: a compact spectrum's full trace into a
    /// single-scalar destination, from the compiled terms alone.
    fn compact_full_trace(
        &self,
        structure: &symtn_tensors::TensorTraceFusionStructure<f64>,
    ) -> Option<D> {
        let spectrum = S::as_host(EXEC, self)?.spectrum()?;
        compact_arms::full_trace_terms(
            structure,
            self.storage_body().space.space().structure(),
            spectrum,
        )
    }
}

/// The multiplicity-free route of `staged`: the resident route of an equal
/// earlier request or the canonical core, resolved without any context,
/// else the rest of the planner under the lease's coefficient lane, which
/// publishes the route. After the caller's `miss` of the same key, the
/// resident route is not looked up again. Why the lane only on a miss: a
/// warm call replays without resolving it.
#[allow(private_bounds)]
fn route_multiplicity_free<R, D>(
    engine: &mut dyn symtn_dense::Engine,
    lease: &mut crate::runtime::ContextLease,
    staged: &mut symtn_tensors::StagedContract<
        '_,
        R,
        symtn_tensors::MultiplicityFreeContractStage<R>,
    >,
    miss: Option<&symtn_tensors::ResidentRouteMiss<'_>>,
) -> Result<symtn_tensors::StorageContractResolution<R::Scalar>, Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
{
    let core = match miss {
        Some(miss) => staged.try_core_after(miss)?,
        None => staged.try_core()?,
    };
    match core {
        symtn_tensors::CoreRoute::Hit(core) => Ok(core),
        symtn_tensors::CoreRoute::Miss(miss) => Ok(D::lane(lease.context())?
            .plan_staged_contract_beyond_core::<R>(engine, staged, miss)?),
    }
}

/// Where a multiplicity-free contraction writes: the `target` a resident
/// route was planned into, or the staged destination.
// Why not box the staged arm: this is one stack temporary of one call, and
// a box would allocate on every staged contraction.
#[allow(clippy::large_enum_variant)]
enum MultiplicityFreeDestination<'t, 's, R> {
    Resident(&'t BoundDynamicFusionMapSpace<R>),
    Staged(symtn_tensors::StagedContract<'s, R, symtn_tensors::MultiplicityFreeContractStage<R>>),
}

/// The one multiplicity-free contraction and composition body, on any
/// storage and for every coefficient lane (TensorKit `tensorcontract!` has
/// no symbol-type dispatch). Into an existing `target`, the resident route
/// of the request is replayed without staging
/// ([`symtn_tensors::resident_contract_route`]); otherwise the destination
/// is staged and checked against `target`, then routed on the engine's
/// context ([`route_multiplicity_free`]). Then `admit` (an `_into` entry's
/// destination ownership), the storage's `kernel` on the route's replay,
/// and the commit, which is `target` when there is one. `S` picks the
/// engine that plans and replays. Checked Generic has no resident arm
/// ([`super::mode_dispatch`]'s `contract_staged_checked_generic`).
///
/// What a hit skips, and why it is safe: the staging and its operand checks
/// are a function of what the route key fixes, and the key's destination is
/// `target` itself, so the resident route was planned into `target`'s
/// structure. A hit needs every stored length to be its space's, which the
/// staging otherwise reports.
#[allow(private_bounds)]
fn contract_resident_or_staged_multiplicity_free<'a, R, D, S, X, T>(
    engines: &mut Engines<'_>,
    [lhs, rhs]: [ContractInput<'a, R>; 2],
    request: symtn_tensors::ContractRequest<'a>,
    target: Option<&'a BoundDynamicFusionMapSpace<R>>,
    admit: impl FnOnce() -> Result<X, Error>,
    kernel: impl FnOnce(
        &mut Engines<'_>,
        ContractReplay<'_, D, R::Scalar>,
        X,
    ) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
    S: ContractExec<R, D>,
{
    let operands = (lhs.operand(), rhs.operand());
    let resident = match target {
        Some(target) if lhs.stored_len_matches() && rhs.stored_len_matches() => {
            symtn_tensors::resident_contract_route(target, operands.0, operands.1, request)?
                .map(|route| (target, route))
        }
        _ => None,
    };
    #[cfg(test)]
    if resident.is_some() {
        super::probe::hit(super::probe::Event::ContractRouteProbe);
    }
    crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        let adjoints;
        let (resolution, admitted, destination) = match resident {
            Some((target, symtn_tensors::ResidentRoute::Hit(resolution))) => (
                resolution,
                admit()?,
                MultiplicityFreeDestination::Resident(target),
            ),
            resident => {
                let miss = match resident {
                    Some((_, symtn_tensors::ResidentRoute::Miss(miss))) => {
                        #[cfg(test)]
                        super::probe::hit(super::probe::Event::ContractRoutePlanned);
                        Some(miss)
                    }
                    _ => None,
                };
                adjoints = [
                    lhs.lazy_adjoint::<MultiplicityFreeAdmissionMode>()?,
                    rhs.lazy_adjoint::<MultiplicityFreeAdmissionMode>()?,
                ];
                let mut staged = symtn_tensors::StagedContract::multiplicity_free(
                    lhs.staged(&adjoints[0]),
                    rhs.staged(&adjoints[1]),
                    request,
                )?;
                if let Some(target) = target {
                    staged.require_destination(target.space())?;
                }
                let admitted = admit()?;
                let resolution = route_multiplicity_free::<R, D>(
                    crate::typed::resolve_engine::<S>(engines),
                    lease,
                    &mut staged,
                    miss.as_ref(),
                )?;
                if let Some(miss) = miss {
                    miss.publish(staged.destination(), &resolution);
                }
                (
                    resolution,
                    admitted,
                    MultiplicityFreeDestination::Staged(staged),
                )
            }
        };
        let written = match &destination {
            MultiplicityFreeDestination::Resident(target) => {
                (target.space(), target.space().required_len())
            }
            MultiplicityFreeDestination::Staged(staged) => {
                (staged.destination(), staged.destination_len())
            }
        };
        let value = kernel(
            engines,
            ContractReplay::new::<MultiplicityFreeTreeLane>(lease, &resolution, written, operands),
            admitted,
        )?;
        let space = match (target, destination) {
            (None, MultiplicityFreeDestination::Staged(staged)) => staged.commit(&resolution)?,
            (Some(target), _) | (None, MultiplicityFreeDestination::Resident(target)) => {
                target.clone()
            }
        };
        Ok((space, value))
    })
}

/// The multiplicity-free owned contraction or composition of two tensors.
#[allow(private_bounds)]
fn contract_owned_multiplicity_free<'a, R, D, S>(
    engines: &mut Engines<'_>,
    lhs: &'a TensorMap<R, D, S>,
    rhs: &'a TensorMap<R, D, S>,
    request: symtn_tensors::ContractRequest<'a>,
) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
    S: ContractExec<R, D>,
{
    #[cfg(test)]
    super::probe::hit(super::probe::Event::ContractSeamCall);
    contract_resident_or_staged_multiplicity_free::<R, D, S, _, _>(
        engines,
        [lhs.contract_side(), rhs.contract_side()],
        request,
        None,
        || Ok(()),
        |engines, replay, ()| S::contract_owned(engines, EXEC, replay, lhs, rhs),
    )
}

#[allow(private_bounds)]
fn contract_multiplicity_free<R, D, S>(
    engines: &mut Engines<'_>,
    lhs: &TensorMap<R, D, S>,
    rhs: &TensorMap<R, D, S>,
    spec: ContractSpec<'_>,
    planar: Option<&symtn_tensors::PlanarContractOrders>,
) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
    S: ContractExec<R, D>,
{
    let output_axes = spec.output_axes();
    contract_owned_multiplicity_free(
        engines,
        lhs,
        rhs,
        contract_request(spec, &output_axes, planar),
    )
}

/// [`contract_multiplicity_free`] written into an existing destination:
/// its space is the body's `target`, then its ownership is admitted.
#[allow(private_bounds)]
#[allow(clippy::too_many_arguments)]
fn contract_into_multiplicity_free<R, D, S>(
    engines: &mut Engines<'_>,
    lhs: &TensorMap<R, D, S>,
    rhs: &TensorMap<R, D, S>,
    spec: ContractSpec<'_>,
    planar: Option<&symtn_tensors::PlanarContractOrders>,
    destination: &mut TensorMap<R, D, S>,
    alpha: D,
    beta: D,
) -> Result<(), Error>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
    S: ContractExec<R, D>,
{
    let output_axes = spec.output_axes();
    // Why a clone: the destination's storage is borrowed mutably below.
    let target = destination.logical_space().clone();
    contract_resident_or_staged_multiplicity_free::<R, D, S, _, _>(
        engines,
        [lhs.contract_side(), rhs.contract_side()],
        contract_request(spec, &output_axes, planar),
        Some(&target),
        move || destination_storage_mut(destination),
        |engines, replay, destination| {
            S::contract_into(engines, EXEC, replay, lhs, rhs, destination, alpha, beta)
        },
    )
    .map(drop)
}

impl<R, D> MultiplicityFreeContractExecution<R> for D
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Scalar: CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + crate::runtime::MultiplicityFreeCoefficientLane<R::Scalar>,
{
    fn contract<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        contract_multiplicity_free(engines, lhs, rhs, spec, planar)
    }

    fn contract_into<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, Self, S>,
        alpha: Self,
        beta: Self,
    ) -> Result<(), Error> {
        contract_into_multiplicity_free(engines, lhs, rhs, spec, planar, destination, alpha, beta)
    }

    fn compose<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        contract_owned_multiplicity_free(engines, lhs, rhs, symtn_tensors::ContractRequest::Compose)
    }

    /// [`contract_resident_or_staged_multiplicity_free`] with no replay. The route it plans
    /// stays in the resident route cache, which the executor probes.
    #[cfg(feature = "autodiff")]
    fn contracted_space(
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        let output_axes = spec.map(ContractSpec::output_axes);
        contract_resident_or_staged_multiplicity_free::<R, Self, Vec<Self>, _, _>(
            engines,
            [ContractInput::direct(lhs), ContractInput::direct(rhs)],
            crate::typed::contract_or_compose_request(spec, &output_axes),
            None,
            || Ok(()),
            |_, _, ()| Ok(()),
        )
        .map(|(space, ())| space)
    }

    /// [`contract_resident_or_staged_multiplicity_free`] into `target`, replayed on the
    /// Host.
    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        engines: &mut Engines<'_>,
        [lhs, rhs]: [PayloadOperand<'_, R, Self>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<Vec<Self>, Error> {
        #[cfg(test)]
        super::probe::hit(super::probe::Event::ContractSeamCall);
        let output_axes = spec.map(ContractSpec::output_axes);
        contract_resident_or_staged_multiplicity_free::<R, Self, Vec<Self>, _, _>(
            engines,
            [ContractInput::payload(lhs), ContractInput::payload(rhs)],
            crate::typed::contract_or_compose_request(spec, &output_axes),
            Some(target),
            || Ok(()),
            |engines, replay, ()| {
                super::contract_ops::host_route_replay_owned::<
                    MultiplicityFreeTreeLane,
                    Self,
                    R::Scalar,
                >(
                    crate::typed::host_engine(engines),
                    replay.lease.context(),
                    replay.resolution,
                    target.space().structure(),
                    (lhs.0.space().structure(), lhs.2),
                    (rhs.0.space().structure(), rhs.2),
                )
            },
        )
        .map(|(_, data)| data)
    }
}

/// Writes TensorKit's `one!` into every coupled-sector block: `δ_ij` with
/// rows and columns taken in TensorKit `fusiontrees` order, so the partial
/// identity of a rectangular block selects the trees TensorKit selects.
///
/// `order_key(sector, dual)` is the provider's `sector_order_key` of `sector`,
/// or of its dual when `dual` is set.
pub(super) fn write_identity_blocks_generic<R, D, E>(
    tensor: &mut TensorMap<R, D>,
    order_key: impl FnMut(SectorId, bool) -> Result<symtn_core::SectorOrderKey, E>,
) -> Result<(), E>
where
    D: TensorScalar,
    E: From<Error>,
{
    let TypedTensorRepr::Owned(body) = &mut tensor.repr else {
        unreachable!()
    };
    write_dense_identity_blocks(Arc::get_mut(body).expect("fresh identity body"), order_key)
}

fn write_dense_identity_blocks<R, D, E>(
    body: &mut TypedTensorBody<R, D>,
    mut order_key: impl FnMut(SectorId, bool) -> Result<symtn_core::SectorOrderKey, E>,
) -> Result<(), E>
where
    D: TensorScalar,
    E: From<Error>,
{
    let regions = {
        let space = body.space.space();
        sector_regions(space.structure(), space.nout())?
    };
    let payload = Arc::get_mut(&mut body.data).expect("fresh identity payload");
    let TypedData::Dense(data) = payload else {
        unreachable!()
    };
    for region in regions.iter() {
        let rows = tensorkit_tree_order(region.row_trees(), &mut order_key)?;
        let cols = tensorkit_tree_order(region.col_trees(), &mut order_key)?;
        let start = region.range().start;
        for (row, col) in rows.into_iter().flatten().zip(cols.into_iter().flatten()) {
            data[start + row + col * region.rows()] = D::from_real(1.0);
        }
    }
    Ok(())
}

/// One slot of a tree's TensorKit iteration key. Each slot position holds
/// the same variant in every tree of one block side.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum TreeOrderSlot {
    /// An uncoupled sector: `sectors(V)` walks its `SectorDict` in `isless`
    /// order.
    Uncoupled(symtn_core::SectorOrderKey),
    /// An inner line: `c ⊗ dual(b)` order, the per-factor positions compared
    /// last factor first.
    Line(Vec<u64>),
    Vertex(usize),
}

/// The matrix index ranges of `trees` (one side of a coupled block, in
/// storage order) listed in TensorKit `fusiontrees` order.
///
/// TensorKit 0.17.1 `FusionTreeIterator` (`src/fusiontrees/iterator.jl`,
/// `_fusiontree_iterate`) varies the last uncoupled sector slowest, then the
/// inner line feeding the top vertex, then that vertex, then recurses into
/// the remaining tree; for two legs `(u₂, u₁, μ)`. Uncoupled sectors iterate
/// as `sectors(V)`, which for a dual leg is `dual(s)` in `V`'s order. Inner
/// lines iterate as `c ⊗ dual(b)`: for every simple TensorKitSectors type
/// that is position order, and for a product (TensorKitSectors 0.3.9
/// `src/product.jl` `⊗`, `Iterators.product`) the first factor varies
/// fastest. SU(N) is the exception: SUNRepresentations iterates a `Dict`
/// (see `docs/sector_id_compatibility.md`). Within a tree, indices stay in
/// storage order, which is TensorKit's column-major subblock order.
///
/// Storage already uses this nesting; the sort remains for the slots where
/// storage order is not TensorKit's: external sectors whose `SectorId` order
/// differs (U(1) ids, dual legs, table object order) and inner lines whose
/// provider channel order differs (products).
fn tensorkit_tree_order<E>(
    trees: &[CoupledTreeExtent],
    order_key: &mut impl FnMut(SectorId, bool) -> Result<symtn_core::SectorOrderKey, E>,
) -> Result<Vec<core::ops::Range<usize>>, E>
where
    E: From<Error>,
{
    let mut ranked = Vec::with_capacity(trees.len());
    for extent in trees {
        let tree = extent.tree();
        let (uncoupled, lines, dual) = (tree.uncoupled(), tree.innerlines(), tree.is_dual());
        let mut key = Vec::with_capacity(3 * uncoupled.len());
        for leg in (1..uncoupled.len()).rev() {
            key.push(TreeOrderSlot::Uncoupled(order_key(
                uncoupled[leg],
                dual[leg],
            )?));
            key.push(if leg >= 2 {
                let line = order_key(lines[leg - 2], false)?;
                TreeOrderSlot::Line(line.positions().iter().rev().copied().collect())
            } else {
                TreeOrderSlot::Uncoupled(order_key(uncoupled[0], dual[0])?)
            });
            key.push(TreeOrderSlot::Vertex(tree.vertices()[leg - 1].get()));
        }
        let len = extent
            .extent()
            .map_err(|error| E::from(Error::from(error)))?;
        ranked.push((key, extent.offset()..extent.offset() + len));
    }
    ranked.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(ranked.into_iter().map(|(_, range)| range).collect())
}

#[cfg(test)]
mod copy_c_scratch_tests;
