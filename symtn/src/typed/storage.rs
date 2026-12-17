//! Sealed storage execution traits: one typed operation body per family,
//! with each storage supplying only its kernels.

use super::*;

pub(super) mod sealed {
    pub trait Sealed: Sized {
        /// Admits the caller's engine for an operation that returns without
        /// any work (an identity permutation, a unit twist): the refusal the
        /// working path would give, so a short circuit never succeeds on an
        /// engine the operation itself refuses.
        fn admit_shortcut_engine(
            _engines: &mut crate::typed::Engines<'_>,
            _storage: &Self,
        ) -> Result<(), crate::typed::Error> {
            Ok(())
        }

        /// The engine of the set that runs this storage's payload, picked
        /// only where an operation admits that payload, so a set never
        /// changes which refusal a call reports first.
        fn resolve<'e>(
            engines: &'e mut crate::typed::Engines<'_>,
        ) -> &'e mut dyn symtn_dense::Engine {
            engines.host()
        }

        /// Finishes `TensorMap::adjoint` from its lazy view: the view itself
        /// for every storage but a tracked one, whose payload is one eager
        /// value with no view, so it records the materialized adjoint.
        fn finish_adjoint<R, D>(
            _engines: &mut crate::typed::Engines<'_>,
            view: crate::typed::TensorMap<R, D, Self>,
        ) -> Result<crate::typed::TensorMap<R, D, Self>, crate::typed::Error> {
            Ok(view)
        }
    }

    /// The proof that a family kernel is called from inside this crate.
    ///
    /// Why not sealing alone: sealing stops external impls, not external
    /// calls through `<S as XExec<R, D>>::method`, and a kernel skips the
    /// admission its typed body owns (`PreparedExec::lease_members` would
    /// hand out the device lease). The field is private and [`EXEC`] is
    /// `pub(crate)`, so no value of this type exists outside the crate.
    #[derive(Clone, Copy)]
    pub struct ExecToken(());

    /// The only [`ExecToken`].
    pub(crate) const EXEC: ExecToken = ExecToken(());
}

impl<D> sealed::Sealed for Vec<D> {
    fn admit_shortcut_engine(engines: &mut Engines<'_>, _: &Self) -> Result<(), Error> {
        admit_host_engine(engines)
    }
}

/// One storage's placement and capability set for rule `R`, payload `D`.
///
/// The family execution traits (e.g. [`ReduceExec`]) are its subtraits. The
/// CUDA impls admit the rules of either admission mode with `f64` categorical
/// coefficients; prepared plans keep multiplicity-free bounds. A rule or payload outside a family's bound has no device method
/// for it at all. The dispatch pattern is
/// described in the "Operation dispatch" section of the `symtn::typed` module
/// documentation.
///
/// Every method of the family takes an `ExecToken` that only this crate can
/// construct, so external code can name a kernel but not call it:
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{PreparedExec, Runtime};
///
/// fn call(_runtime: &Runtime) {
///     let _kernel = <Vec<f64> as PreparedExec<U1FusionRule, f64>>::lease_members;
/// }
/// ```
///
/// ```compile_fail,E0061
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{PreparedExec, Runtime};
///
/// fn call(engine: &mut dyn symtn::typed::Engine, _runtime: &Runtime) {
///     let _lease = <Vec<f64> as PreparedExec<U1FusionRule, f64>>::lease_members(engine);
/// }
/// ```
#[doc(hidden)]
pub trait TypedStorage<R, D>: TensorStorage<D> + sealed::Sealed + Sized + 'static {
    /// The compact-representation bridge: `Some(t)` on Host, `None` on CUDA.
    ///
    /// Only compact arms may branch on it; CUDA tensors never hold compact
    /// data, since `place` densifies and every device kernel outputs dense.
    fn as_host(_: ExecToken, t: &TensorMap<R, D, Self>) -> Option<&TensorMap<R, D>>;

    /// [`Self::as_host`] for a compact arm's existing destination.
    fn as_host_mut(_: ExecToken, t: &mut TensorMap<R, D, Self>) -> Option<&mut TensorMap<R, D>>;

    /// The inverse of [`Self::as_host`] for a compact arm's result. Reached
    /// only after `as_host` returned `Some`, so the CUDA impl's error is
    /// unreachable.
    fn from_host(_: ExecToken, t: TensorMap<R, D>) -> Result<TensorMap<R, D, Self>, Error>;
}

impl<R, D: 'static> TypedStorage<R, D> for Vec<D> {
    fn as_host(_: ExecToken, t: &TensorMap<R, D, Self>) -> Option<&TensorMap<R, D>> {
        Some(t)
    }

    fn as_host_mut(_: ExecToken, t: &mut TensorMap<R, D, Self>) -> Option<&mut TensorMap<R, D>> {
        Some(t)
    }

    fn from_host(_: ExecToken, t: TensorMap<R, D>) -> Result<TensorMap<R, D, Self>, Error> {
        Ok(t)
    }
}

impl<R, D, S: TypedStorage<R, D>> TensorMap<R, D, S> {
    /// [`sealed::Sealed::admit_shortcut_engine`] for this tensor's stored
    /// payload, called by every short circuit before it returns a clone.
    pub(super) fn admit_shortcut_engine(&self, engines: &mut Engines<'_>) -> Result<(), Error> {
        match self.storage_body().data.as_ref() {
            TypedData::Dense(storage) => {
                <S as sealed::Sealed>::admit_shortcut_engine(engines, storage)
            }
            // A compact spectrum lives on the Host only.
            TypedData::Diagonal(_) => admit_host_engine(engines),
        }
    }
}

/// Admits the caller's engine for a Host value operation: the check every
/// Host region makes before it runs, for entries whose arithmetic needs no
/// token, so it takes none. A broken CPU engine, a CUDA engine or any other
/// engine is a typed error, never a serial fallback.
pub(crate) fn admit_host_engine(engines: &mut Engines<'_>) -> Result<(), Error> {
    Ok(symtn_operations::host_pool::admit(host_engine(engines))?)
}

/// Runs `f` on the transform or contraction lease of the engine that runs
/// storage `S` ([`crate::runtime::ContextLease::with_engine`]).
pub(crate) fn with_context_lease<S: sealed::Sealed, T>(
    engines: &mut Engines<'_>,
    f: impl FnOnce(&mut Engines<'_>, &mut crate::runtime::ContextLease) -> T,
) -> T {
    crate::runtime::ContextLease::with_engine(engines, S::resolve, f)
}

/// The engine of the set that runs storage `S`'s payloads.
pub(crate) fn resolve_engine<'e, S: sealed::Sealed>(
    engines: &'e mut Engines<'_>,
) -> &'e mut dyn Engine {
    S::resolve(engines)
}

/// The engine of the set that runs Host (`Vec`) payloads.
pub(crate) fn host_engine<'e>(engines: &'e mut Engines<'_>) -> &'e mut dyn Engine {
    resolve_engine::<Vec<()>>(engines)
}
