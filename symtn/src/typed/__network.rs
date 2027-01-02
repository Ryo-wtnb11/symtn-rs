//! The seam `symtn-network` drives: values kept in the home engine, parked
//! destinations, and the slicing and replay hooks of `Network` execution.
//!
//! Not part of the facade. Every item here exists for `symtn-network`, which
//! sits above this crate and so cannot reach `pub(crate)` items; keeping them
//! in one hidden module keeps them out of the inherent namespaces of
//! [`Tensor`] and [`GradedSpace`].

use super::*;
use crate::sector::RuleIdentity;

pub use super::contract_ops::ContractExec;
pub use super::dispatch::{
    TypedAdjointSpace, TypedSpaceModeDispatch, TypedTensorContractDispatch,
    TypedTensorModeDispatch, TypedTensorRootDispatch, TypedTensorTransformDispatch,
};
pub use super::transform_ops::TransformExec;
pub use symtn_tensors::admit_braiding;

pub use super::network_seam::NetworkDegeneracyRestriction;
pub use super::tensor_repr::{NetworkPayloadStorage, NetworkReuseClass, ProviderDetachedTensor};

/// The tensor `destination` writes into.
pub fn destination<'a, T, D>(destination: &'a Dest<'_, T, D>) -> &'a T {
    match destination {
        Dest::Overwrite(out) | Dest::Accumulate(out) | Dest::Scaled { out, .. } => out,
    }
}

/// The engine that keeps the state of a network call on `tensors`
/// ([`NetworkPayloadStorage::network_home`]). It depends only on the set and
/// the operands, so a call's checkout and check-in meet the same engine.
fn network_home<'a, R, D, S>(
    engines: &'a mut Engines<'_>,
    tensors: &[&Tensor<R, D, S>],
) -> &'a mut dyn Engine
where
    S: NetworkPayloadStorage<D>,
{
    let first = tensors
        .iter()
        .find_map(|tensor| match tensor.storage_body().data.as_ref() {
            TypedData::Dense(data) => Some(&**data),
            TypedData::Diagonal(_) => None,
        });
    S::network_home(engines, first)
}

/// Takes the value of type `T` that the home engine of a network call on
/// `tensors` keeps (see [`checkin_engine_value`]) out of it; `None` when none
/// is kept.
pub fn checkout_engine_value<T: Send + 'static, R, D, S>(
    engines: &mut Engines<'_>,
    tensors: &[&Tensor<R, D, S>],
) -> Option<T>
where
    S: NetworkPayloadStorage<D>,
{
    symtn_dense::engine_slot::checkout(network_home(engines, tensors))
}

/// Keeps `value` in the extension store of the home engine of a network call
/// on `tensors`: the CUDA engine of the operands' device for CUDA payloads,
/// else the engine that runs Host payloads (a single engine, a
/// `HeteroEngine`'s CPU engine, an `AdSession`'s engine). Admitted, shed or
/// dropped under that store's limits, which may follow `need`, as
/// `symtn_dense::engine_slot::checkin` decides.
pub fn checkin_engine_value<T: Send + 'static, R, D, S>(
    engines: &mut Engines<'_>,
    tensors: &[&Tensor<R, D, S>],
    value: T,
    charge: fn(&T) -> usize,
    need: fn(&T) -> usize,
    shed: fn(&mut T, usize),
) where
    S: NetworkPayloadStorage<D>,
{
    let home = network_home(engines, tensors);
    symtn_dense::engine_slot::checkin(home, value, charge, need, shed);
}

/// Reads the value of type `T` that the engine running `cx`'s Host payloads
/// keeps, without taking it out.
pub fn peek_engine_value<T: Send + 'static, O>(
    cx: &mut (impl ExecContext + ?Sized),
    f: impl FnOnce(Option<&T>) -> O,
) -> O {
    symtn_dense::engine_slot::peek(cx.engines().host(), f)
}

/// The device ordinal of the caller's CUDA engine, once every payload of
/// `tensors` is admitted as that engine's: a non-CUDA engine, or a tensor of
/// another engine (also on the same ordinal), is a typed refusal. Opens no
/// device work.
#[cfg(feature = "cuda")]
pub fn cuda_engine_device<R, D: CudaPayload>(
    cx: &mut (impl ExecContext + ?Sized),
    tensors: &[&Tensor<R, D, CudaStorage<D>>],
) -> Result<usize, Error> {
    let engines = &mut cx.engines();
    cuda_engine_device_impl(engines, tensors)
}

#[cfg(feature = "cuda")]
fn cuda_engine_device_impl<R, D: CudaPayload>(
    engines: &mut Engines<'_>,
    tensors: &[&Tensor<R, D, CudaStorage<D>>],
) -> Result<usize, Error> {
    let payloads: Vec<&CudaDenseStorage> = tensors
        .iter()
        .filter_map(|tensor| match tensor.storage_body().data.as_ref() {
            TypedData::Dense(storage) => Some(&storage.0),
            TypedData::Diagonal(_) => None,
        })
        .collect();
    let ordinal = payloads.first().map(|payload| payload.device());
    let lease = crate::engine_lease::cuda_call(engines.cuda(ordinal))?;
    ensure_cuda_owns(&lease, "network", &payloads)?;
    Ok(lease.device())
}

/// Admits every part of `tensors` as an engine's of the set (a Host part
/// needs its CPU engine): the [`cuda_engine_device`] check for [`Mixed`]
/// payloads. Opens no device work.
#[cfg(feature = "cuda")]
pub fn admit_mixed_tensors<R, D: CudaPayload>(
    cx: &mut (impl ExecContext + ?Sized),
    tensors: &[&Tensor<R, D, Mixed<D>>],
) -> Result<(), Error> {
    super::hetero::admit_tensors(&mut cx.engines(), "network", tensors)
}

/// The admission of tracked network operands, decided before the plan
/// lookup: `cx` is the [`super::AdSession`] every step records on.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `cx` is not an [`super::AdSession`].
#[cfg(feature = "autodiff")]
pub fn admit_tracked_engine(cx: &mut (impl ExecContext + ?Sized)) -> Result<(), Error> {
    super::autodiff::admit_tracked_engine(&mut cx.engines())
}

/// The block residency of the payload `tensor` stores (a lazy adjoint's is
/// its parent's); `None` for a compact payload.
pub fn network_block_residency<R, D, S>(tensor: &Tensor<R, D, S>) -> Option<S::BlockResidency>
where
    S: NetworkPayloadStorage<D>,
{
    match tensor.storage_body().data.as_ref() {
        TypedData::Dense(data) => Some(data.block_residency()),
        TypedData::Diagonal(_) => None,
    }
}

/// Parks an ordinary dense destination without its provider.
pub fn detach_provider<R, D, S>(tensor: Tensor<R, D, S>) -> Option<ProviderDetachedTensor<D, S>> {
    tensor.detach_provider()
}

/// Identity and retained bytes of the dense payload allocation `tensor` owns.
pub fn network_owned_payload<R, D, S>(tensor: &Tensor<R, D, S>) -> Option<(usize, usize)>
where
    S: NetworkPayloadStorage<D>,
{
    tensor.network_owned_payload()
}

/// The representation `tensor` has after an optional adjoint.
pub fn network_reuse_class<R, D, S>(tensor: &Tensor<R, D, S>, adjoint: bool) -> NetworkReuseClass {
    tensor.network_reuse_class(adjoint)
}

/// Whether `tensor`, after an optional adjoint, has the expected legs and
/// representation; allocation-free.
pub fn network_input_metadata_matches<R, D, S>(
    tensor: &Tensor<R, D, S>,
    adjoint: bool,
    expected_legs: &[SectorLeg],
    expected_class: NetworkReuseClass,
) -> bool
where
    R: TypedSectorAdmission,
{
    tensor.network_input_metadata_matches(adjoint, expected_legs, expected_class)
}

/// The stored logical leg of source axis `axis`.
pub fn network_source_leg<R, D, S>(tensor: &Tensor<R, D, S>, axis: usize) -> Option<&SectorLeg> {
    tensor.network_source_leg(axis)
}

/// Restricts tensor-local degeneracy coordinates for network slicing.
pub fn network_restrict_degeneracies<R, D>(
    tensor: &Tensor<R, D>,
    adjoint: bool,
    restrictions: &[NetworkDegeneracyRestriction],
) -> Result<Tensor<R, D>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    tensor.network_restrict_degeneracies(adjoint, restrictions)
}

/// Whether `tensor` stores a compact diagonal payload.
pub fn network_has_compact_payload<R, D>(tensor: &Tensor<R, D>) -> bool
where
    D: TensorScalar,
{
    tensor.network_has_compact_payload()
}

/// A zero tensor on `tensor`'s provider over the given effective legs.
pub fn network_zeros_from_effective_legs<R, D>(
    tensor: &Tensor<R, D>,
    codomain: &[GradedSpace<R>],
    domain: &[GradedSpace<R>],
) -> Result<Tensor<R, D>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    tensor.network_zeros_from_effective_legs(codomain, domain)
}

/// Adds every block of `source` into the matching rectangle of `destination`.
pub fn network_scatter_add_assign<R, D>(
    cx: &mut (impl ExecContext + ?Sized),
    destination: &mut Tensor<R, D>,
    source: &Tensor<R, D>,
    ranges: &[Option<std::ops::Range<usize>>],
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let engines = &mut cx.engines();
    network_scatter_add_assign_impl(engines, destination, source, ranges)
}

fn network_scatter_add_assign_impl<R, D>(
    engines: &mut Engines<'_>,
    destination: &mut Tensor<R, D>,
    source: &Tensor<R, D>,
    ranges: &[Option<std::ops::Range<usize>>],
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    destination.network_scatter_add_assign(engines, source, ranges)
}

/// The raw logical leg of `space`, for typed network replay admission.
pub fn network_sector_leg<R>(space: &GradedSpace<R>) -> &SectorLeg {
    space.network_sector_leg()
}

/// Whether two lowered legs, each `(stored leg, read as its dual)`, may be
/// contracted: the second must be the dual of the first, decided by
/// symtn-core's contracted-leg rule, so a warm dual map under `identity`
/// (the provider's rule identity) asks the provider nothing. `Ok(false)` is a
/// leg mismatch; a provider error, or a dual that is not injective on a leg
/// (`GradedSpace::dual`'s error), is returned as the facade error.
pub fn network_legs_contract<R>(
    provider: &R,
    identity: &RuleIdentity,
    (lhs, lhs_dualised): (&SectorLeg, bool),
    rhs: (&SectorLeg, bool),
) -> Result<bool, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    enum LegError<E> {
        Mismatch,
        Facade(E),
    }
    impl<E> From<CoreError> for LegError<E> {
        fn from(_: CoreError) -> Self {
            Self::Mismatch
        }
    }
    // The core rule compares the first leg's domain view, its dual, with the
    // second. The axes only name a `CoreError`, which is read as a mismatch.
    let checked = symtn_core::validate_contracted_leg_by(
        (lhs, !lhs_dualised),
        rhs,
        (0, 0),
        identity,
        |sector| {
            TypedSectorAdmission::try_dual_id(provider, sector).map_err(|error| {
                LegError::Facade(<R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(
                    EXEC, error,
                ))
            })
        },
        |sector| {
            LegError::Facade(Error::InvalidArgument(format!(
                "dual map is not injective: sector {sector:?} appears multiple times"
            )))
        },
    );
    match checked {
        Ok(()) => Ok(true),
        Err(LegError::Mismatch) => Ok(false),
        Err(LegError::Facade(error)) => Err(error),
    }
}
