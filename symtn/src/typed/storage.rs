//! Sealed storage execution traits: one typed operation body per family,
//! with each storage supplying only its kernels.

use super::reduction_ops::{ReduceExec, ScaleByInverse};
use super::twist_flip::TwistExec;
use super::*;

pub(super) mod sealed {
    /// Why no [`ExecToken`], though a storage bound ([`super::TensorStore`],
    /// `ContractExec`) reaches these methods from outside: none runs a kernel
    /// or skips an admission. `admit_shortcut_engine` only checks; `resolve`
    /// returns an engine the caller itself put in the set; `finish_adjoint`
    /// returns its argument, or records the adjoint of a tracked tensor as
    /// `TensorMap::adjoint` does.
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

    /// The proof that a method is called from inside this crate, for the
    /// traits a caller reaches through a bound it can name.
    ///
    /// Why not sealing alone: sealing stops external impls, not external
    /// calls through `<S as ContractExec<R, D>>::method`, and a kernel skips
    /// the admission its typed body owns. The field is private and [`EXEC`] is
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
/// The family execution traits (e.g. `ReduceExec`) are its subtraits. The
/// CUDA impls admit the rules of either admission mode with `f64` categorical
/// coefficients; prepared plans keep multiplicity-free bounds. A rule or
/// payload outside a family's bound has no device method for it at all. The
/// dispatch pattern is described in the "Operation dispatch" section of the
/// module documentation of `typed.rs`.
///
/// [`TensorStore`], and `ContractExec` and `TransformExec`, which
/// `symtn-network` names, bring this trait into a caller's bounds, so its
/// methods take an `ExecToken` that only this crate can construct:
///
/// ```compile_fail,E0061
/// use symtn::{TensorMap, __network::ContractExec};
/// fn call<R, S: ContractExec<R, f64>>(t: TensorMap<R, f64>) { let _ = S::from_host(t); }
/// ```
///
/// The families outside [`TensorStore`] and that seam are in no bound a caller
/// can name, so their kernels do not resolve at all:
///
/// ```compile_fail,E0599
/// use symtn::__network::ContractExec;
/// fn call<R, S: ContractExec<R, f64>>() { let _ = S::lease_members; }
/// ```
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
/// storage `S` ([`crate::engine_lease::ContextLease::with_engine`]).
pub(crate) fn with_context_lease<S: sealed::Sealed, T>(
    engines: &mut Engines<'_>,
    f: impl FnOnce(&mut Engines<'_>, &mut crate::engine_lease::ContextLease) -> T,
) -> T {
    crate::engine_lease::ContextLease::with_engine(engines, S::resolve, f)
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

/// The one bound generic code over a payload storage names: for
/// `S: TensorStore<R, D>`, every operation of [`TensorMap`]`<R, D, S>` that all
/// storages have (Host `Vec<D>`; `CudaStorage<D>` and `Mixed<D>`, feature
/// `cuda`; `Tracked`, feature `autodiff`) is available, so one function body
/// serves them all.
///
/// It stands beside the bounds on the rule and the scalar, which a bound on
/// `S` cannot imply: `R: TensorRule<D>`, and `D: TensorScalar`, or
/// `D: FactorizationScalar` where the body factorizes.
///
/// ```
/// use symtn::bounds::{FactorizationScalar, TensorRule, TensorStore};
/// use symtn::sector::{charge, U1FusionRule};
/// use symtn::{CpuEngine, Error, ExecContext, GradedSpace, Svd, TensorMap, Truncation};
///
/// /// The two-site tensor `a · b` cut to a bond of `chi`: an isometry and the
/// /// normalized rest.
/// fn two_site<R, D, S>(
///     cx: &mut (impl ExecContext + ?Sized),
///     a: &TensorMap<R, D, S>,
///     b: &TensorMap<R, D, S>,
///     chi: usize,
/// ) -> Result<(TensorMap<R, D, S>, TensorMap<R, D, S>), Error>
/// where
///     R: TensorRule<D>,
///     D: FactorizationScalar,
///     S: TensorStore<R, D>,
/// {
///     let theta = a.compose(cx, b)?;
///     let (Svd { u, s, vh }, _) = theta.svd_trunc(cx, &[0, 1], &[2, 3], &Truncation::rank(chi))?;
///     // The spectrum is real; `convert` gives it the payload's scalar.
///     let s = s.convert::<D>(cx)?;
///     Ok((u, s.compose(cx, &vh)?.normalize(cx)?))
/// }
///
/// let engine = &mut CpuEngine::serial();
/// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)])?;
/// let a: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v, &v], [&v], 1)?;
/// let b: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v], [&v, &v], 2)?;
/// let (_, rest) = two_site(engine, &a, &b, 2)?;
/// assert!((rest.norm(engine)? - 1.0).abs() < 1e-12);
///
/// // The same function records a tracked update (feature `autodiff`). A
/// // tracked factorization needs the tolerances of its derivative first.
/// # #[cfg(feature = "autodiff")]
/// # {
/// use symtn::{AdRuntime, DegeneracyPolicy, FactorizationAdTol};
/// let ad = AdRuntime::new()?;
/// let session = &mut ad.session(engine)?;
/// session.set_factorization_tol(FactorizationAdTol {
///     degeneracy_atol: 1e-12,
///     rank_atol: 1e-12,
///     gauge_atol: 1e-10,
///     policy: DegeneracyPolicy::Strict,
/// })?;
/// let (a, b) = (session.variable(&a)?, session.variable(&b)?);
/// let (_, tracked) = two_site(session, &a, &b, 2)?;
/// let tracked = session.value(&tracked)?;
/// for (got, want) in tracked.dense_data()?.iter().zip(rest.dense_data()?) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// # }
/// # Ok::<(), Error>(())
/// ```
///
/// # Operations
///
/// | For | Methods |
/// |---|---|
/// | Linear | [`scale`](TensorMap::scale), [`axpby`](TensorMap::axpby), [`axpby_into`](TensorMap::axpby_into), [`zeros_like`](TensorMap::zeros_like) |
/// | Reductions | [`norm`](TensorMap::norm), [`norm_with`](TensorMap::norm_with), [`normalize`](TensorMap::normalize), [`inner`](TensorMap::inner) |
/// | Legs | [`permute`](TensorMap::permute), [`braid`](TensorMap::braid), [`transpose`](TensorMap::transpose), [`repartition`](TensorMap::repartition), each with its `_into`; [`adjoint`](TensorMap::adjoint), [`twist`](TensorMap::twist) |
/// | Products | [`compose`](TensorMap::compose); [`contract`](TensorMap::contract), [`planar_contract`](TensorMap::planar_contract), each with its `_into` |
/// | Partial trace | [`trace_pairs`](TensorMap::trace_pairs), [`trace_pairs_into`](TensorMap::trace_pairs_into) |
/// | Factorizations | [`qr_compact`](TensorMap::qr_compact), [`svd_compact`](TensorMap::svd_compact), [`svd_trunc`](TensorMap::svd_trunc), [`eigh_full`](TensorMap::eigh_full) |
/// | Spectrum to payload scalar | [`convert`](TensorMap::convert)`::<D>` of the real `s` or `d` factor |
///
/// `S::Norm` and `S::Inner` are what `norm` and `inner` return, and
/// `S::Spectrum` is the storage of the real factor. Any other operation on
/// that factor needs `R: TensorRule<Real>, S::Spectrum: TensorStore<R, Real>`
/// with `Real` the payload's real scalar. The bound admits types only: a
/// storage may still refuse an argument of a covered operation with a typed
/// error, as the device does `norm_with(p)` for `p != 2`.
///
/// # Operations that need a concrete storage
///
/// A storage lacks these, so they are not in the bound and a generic body
/// that calls one does not compile:
///
/// | Method | Missing on | Write instead |
/// |---|---|---|
/// | [`tr`](TensorMap::tr) | `CudaStorage`, `Mixed` | `id.inner(cx, t)`, with the identity `id` on `t`'s codomain a parameter on storage `S` |
/// | [`scalar`](TensorMap::scalar) | `CudaStorage`, `Mixed` | [`inner`](TensorMap::inner) of the last two factors, instead of contracting them to rank 0 |
/// | [`lq_compact`](TensorMap::lq_compact) | `CudaStorage`, `Mixed` | [`svd_compact`](TensorMap::svd_compact), whose `vh` is the right isometry and `u · s` the rest |
/// | [`left_polar`](TensorMap::left_polar), [`right_polar`](TensorMap::right_polar) | `CudaStorage`, `Mixed` | [`svd_compact`](TensorMap::svd_compact): the isometry is `u · vh`, the positive factor `vh† · s · vh` or `u · s · u†` |
/// | [`restrict_leg`](TensorMap::restrict_leg), [`embed_leg`](TensorMap::embed_leg) | `Mixed` | [`svd_trunc`](TensorMap::svd_trunc) to cut a bond; else a function over the concrete storage |
/// | [`flip`](TensorMap::flip) | `CudaStorage`, `Mixed` | a function over the concrete storage |
/// | [`materialize`](TensorMap::materialize) | `Tracked`, whose [`adjoint`](TensorMap::adjoint) is already materialized | a function over the concrete storage |
/// | [`place`](TensorMap::place) | `Tracked` | place at the caller, around the generic function; it names a concrete engine |
/// | [`StackedTensorMap`], its methods and the prepared plans | `Mixed`, `Tracked` | a function over the concrete storage |
///
/// Constructors, `otimes`, `cat`, `exp`, `solve` and the other methods of
/// `TensorMap<R, D>` alone are Host operations: build on the Host, then place
/// or track.
///
/// ```compile_fail,E0599
/// use symtn::bounds::{TensorRule, TensorScalar, TensorStore};
/// use symtn::{ExecContext, TensorMap};
/// fn trace<R, D, S>(cx: &mut impl ExecContext, t: &TensorMap<R, D, S>)
/// where
///     R: TensorRule<D>,
///     D: TensorScalar,
///     S: TensorStore<R, D>,
/// {
///     let _ = t.tr(cx);
/// }
/// ```
///
/// # Which bound to add
///
/// | The function | Write |
/// |---|---|
/// | takes any storage | `S: TensorStore<R, D>` |
/// | takes a device tensor over a generic rule | `CudaStorage<D>: TensorStore<R, D>` (or `Mixed<D>`): a device needs a rule with `f64` symbols |
/// | takes a tracked tensor over a generic rule | `R: TensorRule<D> + Send + Sync`, which gives `Tracked: TensorStore<R, D>` |
/// | writes `symtn-network`'s `contract!` | `TensorMap<R, D, S>: NetworkOperand<Error = Error>` too |
///
/// An error that names an `…Exec` trait means the storage lacks the operation
/// or one of these bounds is missing; the trait itself cannot be named.
///
/// It is blanket-implemented from the crate's sealed family traits, so it
/// cannot be implemented by hand, and no kernel of theirs can be called
/// through it: a method of a crate-private family is private, one of a public
/// family takes an `ExecToken`.
///
/// ```compile_fail,E0624
/// use symtn::bounds::{TensorRule, TensorScalar, TensorStore};
/// fn kernel<R: TensorRule<D>, D: TensorScalar, S: TensorStore<R, D>>() { let _ = S::combine; }
/// ```
///
/// ```compile_fail,E0061
/// use symtn::bounds::{TensorRule, TensorScalar, TensorStore};
/// fn kernel<R: TensorRule<D>, D: TensorScalar, S: TensorStore<R, D>>(d: D) { let _ = S::host_inner(d); }
/// ```
#[allow(private_bounds)]
pub trait TensorStore<R, D>:
    ElementwiseExec<R, D>
    + ReduceExec<R, D, Norm: ScaleByInverse<R, D, Self>>
    + TransformExec<R, D>
    + TwistExec<R, D>
    + ContractExec<R, D>
    + TraceExec<R, D>
    + FactorExec<R, D, Spectrum: ConvertExec<R, RealOf<D>, D, Output = Self>>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
}

impl<R, D, S> TensorStore<R, D> for S
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ElementwiseExec<R, D>
        + ReduceExec<R, D, Norm: ScaleByInverse<R, D, S>>
        + TransformExec<R, D>
        + TwistExec<R, D>
        + ContractExec<R, D>
        + TraceExec<R, D>
        + FactorExec<R, D, Spectrum: ConvertExec<R, RealOf<D>, D, Output = S>>,
{
}
