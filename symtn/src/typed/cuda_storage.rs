use super::storage::sealed;
use super::*;

impl<D: CudaPayload> sealed::Sealed for CudaStorage<D> {
    /// Planning and the transform or contraction lease only need a CUDA
    /// engine; the device call itself resolves by the payload's ordinal
    /// ([`cuda_engine`]).
    fn resolve<'e>(engines: &'e mut Engines<'_>) -> &'e mut dyn Engine {
        engines.cuda(None)
    }

    fn admit_shortcut_engine(engines: &mut Engines<'_>, storage: &Self) -> Result<(), Error> {
        let cuda = crate::engine_lease::cuda_context(cuda_engine(engines, storage))?;
        ensure_cuda_owns(&cuda, "shortcut", &[&storage.0])
    }
}

/// The engine of the set that runs `payload`: the slot of its ordinal.
pub(crate) fn cuda_engine<'e, D: CudaPayload>(
    engines: &'e mut Engines<'_>,
    payload: &CudaStorage<D>,
) -> &'e mut dyn Engine {
    engines.cuda(Some(payload.0.device()))
}

/// The admission modes whose rules have device kernels, as a bound on
/// `R::Mode`: either mode, with `f64` categorical coefficients, which the
/// device converts to the payload once per prepared structure. Prepared plans
/// keep their own multiplicity-free bounds.
///
/// Why a marker on the mode rather than on the rule: the multiplicity-free and
/// checked-Generic rule bounds are not disjoint to the coherence checker, while
/// the two mode types are. The module is private, so the trait is unnameable
/// outside the crate and no third impl can exist.
pub trait CudaAdmission<R> {}

impl<R> CudaAdmission<R> for MultiplicityFreeAdmissionMode where
    R: MultiplicityFreeRigidSymbols<Scalar = f64> + CheckedFusionAlgebra + SectorCodec
{
}

impl<R> CudaAdmission<R> for CheckedGenericAdmissionMode where
    R: CheckedGenericRigidSymbols<Scalar = f64>
{
}

impl<R, D> TypedStorage<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn as_host(_: ExecToken, _: &TensorMap<R, D, Self>) -> Option<&TensorMap<R, D>> {
        None
    }

    fn as_host_mut(_: ExecToken, _: &mut TensorMap<R, D, Self>) -> Option<&mut TensorMap<R, D>> {
        None
    }

    fn from_host(_: ExecToken, _: TensorMap<R, D>) -> Result<TensorMap<R, D, Self>, Error> {
        Err(Error::UnsupportedOnDevice(
            "compact diagonal storage is host-only".to_string(),
        ))
    }
}

impl<R, D, To> ConvertExec<R, D, To> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload + PayloadConversion<To>,
    To: CudaPayload,
{
    type Output = CudaStorage<To>;

    fn convert(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, To, CudaStorage<To>>, Error> {
        // Why materialize rather than convert the parent and keep the view:
        // the Host conversion returns an owned tensor, and so does this one.
        let owned;
        let t = if matches!(t.repr, TypedTensorRepr::Adjoint(_)) {
            owned = t.materialize(&mut *engines)?;
            &owned
        } else {
            t
        };
        let source = t.direct_cuda_storage("convert")?;
        let mut cuda = crate::engine_lease::cuda_context(cuda_engine(engines, source))?;
        ensure_cuda_owns(&cuda, "convert", &[&source.0])?;
        let output = source.cast::<To>(&mut cuda)?;
        Ok(TensorMap::published(t.logical_space().clone(), output))
    }
}
