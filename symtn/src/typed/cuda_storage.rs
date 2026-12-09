use super::storage::sealed;
use super::*;

impl<D: CudaPayload> sealed::Sealed for CudaStorage<D> {
    fn admit_shortcut_engine(engine: &mut dyn Engine, storage: &Self) -> Result<(), Error> {
        let lease = crate::runtime::cuda_call(engine)?;
        ensure_cuda_owns(&lease, "shortcut", &[&storage.0])
    }
}

/// The admission modes whose rules have device kernels, as a bound on
/// `R::Mode`: either mode, with `f64` categorical coefficients, which the
/// device converts to the payload once per prepared structure. Factorizations
/// and prepared plans keep their own multiplicity-free bounds.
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
