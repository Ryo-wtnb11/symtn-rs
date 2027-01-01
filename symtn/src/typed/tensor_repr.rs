use super::*;

/// Storage shared by every clone of one typed tensor map: the admitted space
/// and its block payload.
pub(super) struct TypedTensorBody<R, D, S = Vec<D>> {
    pub(super) space: BoundDynamicFusionMapSpace<R>,
    /// Why the payload carries its own reference count rather than sitting
    /// inline in the body: an operation that rewrites only the *space* and
    /// leaves every stored value where it is — inserting or removing a unit
    /// leg, whose trivial sector adds no block and reorders nothing — must be
    /// an O(1) metadata edit. Inline, such an operation would have to copy the
    /// whole `Vec<D>` to build a body with the new space; behind this `Arc` it
    /// clones a pointer. That O(1)-reuse argument holds for **dense payloads
    /// only**: `TypedData::Diagonal` is a bond-space-only representation, and
    /// reusing one under a rewritten non-bond space would leave `spectrum()`
    /// returning `Some` and send `exp`/`inv`/`pinv`/`scale` down their compact
    /// elementwise arms on a tensor that is no longer an endomorphism. The
    /// unit-leg payload contract is therefore: materialize a compact payload to
    /// dense *before* changing the space, exactly as the references do —
    /// TensorKit 0.17 shares `t.data` only for ordinary `TensorMap` and routes
    /// `DiagonalTensorMap` through the generic similar+block-copy branch
    /// (`src/tensors/indexmanipulations.jl:124-136,158-195`).
    /// [`Tensor::shareable_dense_payload`] holds that contract: a dense
    /// payload is shared at pointer cost, a compact one is materialized into
    /// a *fresh* dense payload (one copy). And `TypedData::Diagonal` must not be
    /// broadened to non-bond spaces without separately proving every compact
    /// fast path (`spectrum`/`exp`/`inv`/`pinv`/`scale`).
    /// Clone-then-modify keeps the same property from the
    /// other side: two *bodies* can share one payload until one of them
    /// writes (the unit-leg operations build new bodies over old dense
    /// payloads; every write route publishes a new payload instead of
    /// reaching through the `Arc`).
    pub(super) data: Arc<TypedData<D, S>>,
}

impl<R, D, S> TypedTensorBody<R, D, S> {
    /// A body holding an already-dense payload.
    pub(super) fn dense(space: BoundDynamicFusionMapSpace<R>, data: S) -> Self {
        Self::new(space, TypedData::Dense(data.into()))
    }

    pub(super) fn new(space: BoundDynamicFusionMapSpace<R>, data: TypedData<D, S>) -> Self {
        Self {
            space,
            data: Arc::new(data),
        }
    }

    /// A body installing an already-shared payload under a (usually
    /// rewritten) space — the unit-leg operations' O(1) dense reuse.
    pub(super) fn with_shared_payload(
        space: BoundDynamicFusionMapSpace<R>,
        data: Arc<TypedData<D, S>>,
    ) -> Self {
        Self { space, data }
    }
}

impl<R, D, S> TypedTensorBody<R, D, S> {
    /// A body holding a compact spectrum payload.
    pub(super) fn diagonal(
        space: BoundDynamicFusionMapSpace<R>,
        spectrum: Vec<symtn_matrixalgebra::SectorSpectrum<D>>,
    ) -> Self {
        Self::new(space, TypedData::Diagonal(spectrum))
    }
}

pub(super) struct TypedAdjointView<R, D, S = Vec<D>> {
    pub(super) parent: Arc<TypedTensorBody<R, D, S>>,
    /// `parent`'s space and its adjoint, derived together.
    pub(super) adjoint: symtn_tensors::LazyAdjointSpace<R>,
}

impl<R, D, S> TypedAdjointView<R, D, S> {
    /// A lazy adjoint over a dense parent.
    ///
    /// Why not a compact diagonal parent: densifying its unstored zeros
    /// through conjugation would publish them as `0-0i`, so every `adjoint`
    /// entry point returns the owned conjugated diagonal through
    /// `compact_adjoint` first, and flip, twist and device transfer only
    /// re-wrap parents that are already dense. Why not a dense-only parent
    /// type: `parent` is the same `Arc` an owned tensor holds, which keeps
    /// adjoint-of-adjoint an `O(1)` handle swap.
    ///
    /// `adjoint` must be derived from `parent`'s space: the lower crate
    /// reads `adjoint.parent()` as the layout of `parent`'s payload.
    pub(super) fn new(
        parent: Arc<TypedTensorBody<R, D, S>>,
        adjoint: symtn_tensors::LazyAdjointSpace<R>,
    ) -> Self {
        debug_assert!(
            matches!(parent.data.as_ref(), TypedData::Dense(_)),
            "a lazy adjoint never holds a compact diagonal parent"
        );
        debug_assert!(
            Arc::ptr_eq(
                adjoint.parent().space().structure(),
                parent.space.space().structure()
            ) || adjoint.parent().space() == parent.space.space(),
            "a lazy adjoint's space pair belongs to its parent"
        );
        Self { parent, adjoint }
    }

    /// The parent payload as an owned tensor, sharing its storage.
    pub(super) fn parent_tensor(&self) -> Tensor<R, D, S> {
        Tensor {
            repr: TypedTensorRepr::Owned(Arc::clone(&self.parent)),
        }
    }

    /// The adjoint space the view reads as.
    pub(super) fn logical_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        self.adjoint.logical()
    }
}

pub(super) fn materialize_unsupported(operation: &'static str) -> Error {
    Error::Unsupported {
        operation,
        alternative: crate::error::Alternative::Materialize,
    }
}

pub(super) enum TypedTensorRepr<R, D, S = Vec<D>> {
    Owned(Arc<TypedTensorBody<R, D, S>>),
    Adjoint(Arc<TypedAdjointView<R, D, S>>),
}

/// Owned physical-basis tensor data on the Host.
///
/// Axes are ordered as all codomain legs followed by all domain legs. Data is
/// column-major (axis 0 varies fastest). Within each leg, entries follow
/// TensorKit's sector order (the provider's `sector_order_key`; U(1):
/// `0, 1, -1, 2, ...`), then degeneracy, then carrier-basis index, with the
/// carrier index varying fastest. A dual space `V'` is listed in `V`'s sector
/// order, the dual basis vector `e^i` at the position of `e_i`.
///
/// This is TensorKit's `convert(Array, t)` layout, so the side of a leg does
/// not change its index order; see [`Tensor::to_array`].
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalDense<D> {
    /// Physical dimension of each axis, in codomain-then-domain order.
    pub shape: Vec<usize>,
    /// Column-major physical entries.
    pub data: Vec<D>,
}

pub(super) fn owned_repr<R, D, S>(body: TypedTensorBody<R, D, S>) -> TypedTensorRepr<R, D, S> {
    TypedTensorRepr::Owned(Arc::new(body))
}

/// A symmetric tensor: a map from its domain to its codomain,
/// `codomain <- domain`, stored as reduced blocks.
///
/// A tensor without a domain is the same type built with an empty side.
/// TensorKit has two names for these, `TensorMap` and `Tensor`.
///
/// ```
/// # use symtn::sector::{charge, U1};
/// # use symtn::{CpuEngine, Error, GradedSpace, Tensor};
/// # fn main() -> Result<(), Error> {
/// # let engine = &mut CpuEngine::serial();
/// # let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
/// # let w = v.dual()?;
/// let map: Tensor<_, f64> = Tensor::zeros(engine, [&v], [&w])?; // v <- w
/// let vector: Tensor<_, f64> = Tensor::zeros(engine, [&v, &w], [])?; // v ⊗ w <- ()
/// # assert_eq!((map.domain_rank(), vector.domain_rank()), (1, 0));
/// # Ok(())
/// # }
/// ```
///
/// `R` is the provider, whose type the tensor keeps.
///
/// `D` is the payload dtype ([`f64`] or [`num_complex::Complex64`]) and is
/// independent of the provider's real categorical coefficient scalar — the
/// same separation TensorKit makes between a tensor's `T` and its sector type.
///
/// `S` is the owned payload storage and defaults to [`Vec<D>`] on the Host.
/// [`Tensor::placement`] reports where it lies; no operation dispatches on
/// that value.
///
/// Host readback exists only when the storage implements
/// [`HostReadableStorage`]:
///
/// ```compile_fail
/// use symtn::{Placement, Tensor};
/// use symtn::expert::TensorStorage;
///
/// struct DeviceStorage(usize);
/// impl TensorStorage<f64> for DeviceStorage {
///     fn len(&self) -> usize { self.0 }
///     fn placement(&self) -> Placement { Placement::Cuda(0) }
/// }
///
/// fn cannot_read<R>(tensor: &Tensor<R, f64, DeviceStorage>) {
///     let _ = tensor.dense_data();
/// }
/// ```
///
/// Naming a storage type and cloning its handle do not require the storage
/// itself to implement [`Clone`]:
///
/// ```
/// use symtn::{Placement, Tensor};
/// use symtn::expert::TensorStorage;
/// use symtn::sector::U1;
///
/// struct OpaqueStorage;
/// impl TensorStorage<f64> for OpaqueStorage {
///     fn len(&self) -> usize { 0 }
///     fn placement(&self) -> Placement { Placement::Cuda(0) }
/// }
///
/// fn clone_handle(tensor: &Tensor<U1, f64, OpaqueStorage>) {
///     let _: Tensor<U1, f64, OpaqueStorage> = tensor.clone();
/// }
/// ```
///
/// Cloning is cheap: the shared body is reference-counted, and cloning does
/// not require `S: Clone`.
///
/// # Operations
///
/// Host storage has every operation. The main ones:
///
/// - construction: [`Tensor::zeros`], [`Tensor::from_subblock_fn`],
///   [`Tensor::rand_with_seed`], [`Tensor::isomorphism`],
///   [`Tensor::isometry`];
/// - inspection: [`Tensor::codomain`], [`Tensor::domain`],
///   [`Tensor::rank`], [`Tensor::codomain_rank`],
///   [`Tensor::domain_rank`], [`Tensor::leg_dims`],
///   [`Tensor::block`], [`Tensor::blocks`], [`Tensor::subblock`],
///   [`Tensor::subblock_count`], [`Tensor::subblock_fusion_trees`],
///   [`Tensor::dense_data`], [`Tensor::scalar`];
/// - index manipulation: [`Tensor::permute`], [`Tensor::braid`],
///   [`Tensor::transpose`], [`Tensor::repartition`],
///   [`Tensor::twist`], [`Tensor::flip`], [`Tensor::insert_unit`],
///   [`Tensor::remove_unit`];
/// - contraction: [`Tensor::contract`], [`Tensor::compose`],
///   [`Tensor::otimes`], [`Tensor::tr`], [`Tensor::trace_pairs`];
/// - linear algebra: [`Tensor::axpby`], [`Tensor::scale`],
///   [`Tensor::norm`], [`Tensor::inner`], [`Tensor::adjoint`];
/// - factorizations: [`Tensor::svd_compact`], [`Tensor::svd_full`],
///   [`Tensor::svd_vals`], [`Tensor::svd_trunc`],
///   [`Tensor::qr_compact`], [`Tensor::qr_full`],
///   [`Tensor::lq_compact`], [`Tensor::lq_full`],
///   [`Tensor::left_polar`], [`Tensor::right_polar`],
///   [`Tensor::left_null`], [`Tensor::right_null`],
///   [`Tensor::eigh_full`], [`Tensor::eigh_vals`], [`Tensor::eigh_trunc`],
///   [`Tensor::eig_full`], [`Tensor::eig_vals`], [`Tensor::eig_trunc`];
/// - truncation of any factorization: [`Tensor::diagview`],
///   [`GradedSpace::find_truncated`], [`GradedSpace::truncspace`], and
///   [`Tensor::restrict_leg`] with a [`LegSelection`] of kept degeneracy
///   positions per sector, contiguous or not;
/// - matrix functions: [`Tensor::exp`], [`Tensor::inv`],
///   [`Tensor::pinv`], [`Tensor::solve`], and the elementwise [`Tensor::map_diagonal`] on
///   compact diagonals;
/// - concatenation: [`Tensor::cat`], [`Tensor::absorb`];
/// - scalar conversion, never implicit: [`Tensor::convert`] (exact
///   widenings and the two lossy narrowings), [`Tensor::zeros_like`],
///   [`Tensor::real`], [`Tensor::imag`].
///
/// [`Tensor::subblock`] is the engine-level view: the
/// [`BlockRef`] it returns carries the raw [`BlockKey`].
/// [`Tensor::subblock_fusion_trees`] reads the same block with the rule's
/// own labels.
///
/// **Device execution** is a storage type, not a runtime switch:
/// `Tensor<R, D, CudaStorage<D>>` (feature `cuda`, created by an explicit
/// [`Tensor::place`] on a `CudaEngine` and left by `place` on a
/// [`CpuEngine`]) shares the Host operation bodies and
/// supplies only its own kernels. The device
/// surface is narrower than Host: an operation whose kernel is not implemented
/// for `CudaStorage` does not exist for it rather than falling back to Host.
/// The [crate documentation](crate) describes device synchronization.
///
/// # Compact diagonal storage
///
/// For Host providers, the `s` factor from `svd_compact` is compact (and stays
/// compact through `restrict_leg` on both legs). The `d` factor of `eigh_full`
/// and `eig_full`, for multiplicity-free and checked `Generic` providers
/// alike, and the `s` factor of `svd_full` when every sector is square, are
/// compact as well.
/// A compact factor holds `Σ_c k_c` values rather than the `Σ_c k_c²`
/// block-diagonal buffer it would fill, which is what TensorKit's
/// `DiagonalTensorMap` is. It is a storage property and not a type: no signature
/// mentions it, [`Tensor::dense_data`] refuses it (call
/// [`Tensor::materialize`] for the dense buffer), and the operations that can exploit
/// it — [`Tensor::compose`], admitted bond-scaling [`Tensor::contract`],
/// [`Tensor::cat`], [`Tensor::absorb`], [`Tensor::scale`],
/// [`Tensor::axpby`], [`Tensor::adjoint`],
/// [`Tensor::trace_pairs`] on its full-pair arm, and the reductions — do so
/// silently. Rank-(1,1) [`Tensor::permute`] and [`Tensor::transpose`]
/// swaps keep the compact result; an admitted [`Tensor::braid`] reads the
/// compact source directly and publishes a dense result. The transform
/// `*_into` entries write a compact source's transformed diagonal into their
/// destination under the same single-term bijection proof. Other transform and
/// contraction geometries use the documented dense route.
///
/// # Persistence
///
/// [`GradedSpace::to_bytes`] and [`Tensor::to_bytes`] write a versioned
/// snapshot of a Host `Vec` space or tensor over a built-in rule (the
/// [`PersistedRule`](crate::sector::PersistedRule) implementors); `from_bytes` rebuilds the rule from the
/// file and validates every label, layout and resource count against
/// [`DecodeLimits`] before allocating. The snapshot stores semantic labels and
/// reduced blocks, never a [`crate::sector::SectorId`]. A rule defined outside
/// symtn persists through the `_with` forms and a [`TypedPersistenceCodec`].
/// The byte layout is in `docs/persistence.md` of the repository.
///
/// # Deliberately absent
///
/// - The rest of the matrix-function family (trigonometric and hyperbolic
///   members, `log`, `sylvester`, a general `sqrt`). Right solves and integer
///   powers are compositions of [`Tensor::adjoint`], [`Tensor::solve`],
///   [`Tensor::inv`] and [`Tensor::compose`] (the zeroth power is
///   [`Tensor::isomorphism`] of the domain onto itself), and elementwise
///   maps of a compact spectrum go through [`Tensor::map_diagonal`]; the
///   power [`Tensor::diagonal_pow`] is the one that Host and `Tracked`
///   storage share.
///   General endomorphism `sqrt` additionally needs a Schur seam that does not
///   exist below this facade.
/// - Operator overloads (`impl Add`, `impl Mul`): they cannot return `Result`,
///   and panicking operators would contradict the passthrough-error contract.
/// - `conj`, which stays design-gated on its open correctness question for
///   non-self-dual sectors. [`Tensor::adjoint`] is the TensorKit-style lazy
///   parent view for dense storage. A compact diagonal, in either admission
///   mode, keeps its direct `O(Σ_c k_c)` conjugation path.
/// - Some outer multiplicity factorizations. Checked `Generic` providers
///   have provider-neutral SVD/QR/LQ, shape-based null spaces, and the admitted
///   matrix-function subset; each operation documents its own lazy-adjoint and
///   compact-storage boundary.
pub struct Tensor<R, D, S = Vec<D>> {
    pub(super) repr: TypedTensorRepr<R, D, S>,
}

impl<R, D, S> AsRef<Self> for Tensor<R, D, S> {
    fn as_ref(&self) -> &Self {
        self
    }
}

/// A dense tensor parked without its rule provider.
///
/// This is an internal ownership seam for the network workspaces an engine
/// keeps between calls. It retains only a validated provider-neutral layout
/// and an owned dense payload; detach/attach never copies or materializes
/// tensor data, and attach binds the layout to the current execution
/// authority's exact provider.
///
/// `S` is the parked payload storage. Host storage parks a `Vec<D>` allocation;
/// a device storage parks its resident device buffer. Parking is a *provider*
/// ownership operation only — it never moves or frees the payload.
#[doc(hidden)]
pub struct ProviderDetachedTensor<D, S = Vec<D>> {
    layout: ValidatedDynamicFusionLayout,
    data: Arc<TypedData<D, S>>,
}

impl<D, S> core::fmt::Debug for ProviderDetachedTensor<D, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ProviderDetachedTensor")
            .finish_non_exhaustive()
    }
}

pub(super) mod network_payload_sealed {
    pub trait Sealed {}
}

/// Payload storage whose retained-byte cost a kept network workspace can
/// charge.
///
/// Host storage reports the bytes its allocation *holds* ([`Vec::capacity`]),
/// because a pooled Host destination keeps its spare capacity and reuses it.
/// Device storage reports `len` bytes: a device buffer is allocated at its
/// exact length and has no separate capacity.
#[doc(hidden)]
pub trait NetworkPayloadStorage<D>:
    TensorStorage<D> + network_payload_sealed::Sealed + 'static
{
    /// Where the payload's blocks live, compared by a network step to keep a
    /// destination only for operands on the residencies it was made from:
    /// `()` for single-device storage.
    type BlockResidency: Eq + Send + Sync + 'static;

    /// Bytes this allocation retains while it is held for reuse.
    fn network_retained_bytes(&self) -> usize;

    fn block_residency(&self) -> Self::BlockResidency;

    /// Conservative bytes `residency` retains, its block layout included: a
    /// workspace holding it may be that layout's last owner.
    fn block_residency_bytes(residency: &Self::BlockResidency) -> usize;

    /// The engine of the set that keeps a network call's state between calls,
    /// `first` being the first dense operand payload: by default the engine
    /// that runs Host payloads.
    fn network_home<'a>(engines: &'a mut Engines<'_>, _first: Option<&Self>) -> &'a mut dyn Engine {
        engines.host()
    }
}

impl<D: 'static> network_payload_sealed::Sealed for Vec<D> {}

impl<D: 'static> NetworkPayloadStorage<D> for Vec<D> {
    type BlockResidency = ();

    fn network_retained_bytes(&self) -> usize {
        self.capacity().saturating_mul(std::mem::size_of::<D>())
    }

    fn block_residency(&self) {}

    fn block_residency_bytes(_: &()) -> usize {
        0
    }
}

#[cfg(feature = "cuda")]
impl<D: symtn_dense::CudaScalar> network_payload_sealed::Sealed for CudaStorage<D> {}

#[cfg(feature = "cuda")]
impl<D: CudaPayload> NetworkPayloadStorage<D> for CudaStorage<D> {
    type BlockResidency = ();

    fn network_retained_bytes(&self) -> usize {
        TensorStorage::len(self).saturating_mul(std::mem::size_of::<D>())
    }

    fn block_residency(&self) {}

    fn block_residency_bytes(_: &()) -> usize {
        0
    }

    /// The CUDA engine of the operands' device, which admission chose the
    /// same way (`cuda_engine_device`).
    fn network_home<'a>(engines: &'a mut Engines<'_>, first: Option<&Self>) -> &'a mut dyn Engine {
        engines.cuda(first.map(|payload| payload.0.device()))
    }
}

/// Storage route used by typed network replay admission.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetworkReuseClass {
    OwnedDense,
    Compact,
    LazyAdjoint,
}

// Why hand-written: the derive would demand `R: Clone`, `D: Clone`, and
// `S: Clone`; none is needed because the representation sits behind `Arc`.
impl<R, D, S> Clone for Tensor<R, D, S> {
    fn clone(&self) -> Self {
        Self {
            repr: match &self.repr {
                TypedTensorRepr::Owned(body) => TypedTensorRepr::Owned(Arc::clone(body)),
                TypedTensorRepr::Adjoint(view) => TypedTensorRepr::Adjoint(Arc::clone(view)),
            },
        }
    }
}

impl<R, D, S> Tensor<R, D, S> {
    /// Removes provider ownership from an ordinary dense destination while
    /// preserving its validated layout and payload allocation.
    ///
    /// This is storage-generic: a device destination parks its resident buffer
    /// exactly as a Host destination parks its `Vec`, because detaching only
    /// drops the provider handle.
    pub(crate) fn detach_provider(self) -> Option<ProviderDetachedTensor<D, S>> {
        let Tensor { repr } = self;
        let TypedTensorRepr::Owned(body) = repr else {
            return None;
        };
        let body = Arc::try_unwrap(body).ok()?;
        if Arc::strong_count(&body.data) != 1 || !matches!(body.data.as_ref(), TypedData::Dense(_))
        {
            return None;
        }
        Some(ProviderDetachedTensor {
            layout: body.space.validated_layout(),
            data: body.data,
        })
    }
}

impl<D, S> ProviderDetachedTensor<D, S> {
    /// Dense allocation bytes and conservative dependent-layout bytes retained
    /// by this parked destination.
    ///
    /// Shared layout descendants are charged per parked destination. This can
    /// over-count, but it keeps the engine store's limit a true ceiling even when the
    /// workspace is the last owner of an Arc-backed layout allocation.
    #[doc(hidden)]
    pub fn retained_dense_capacity_bytes(&self) -> usize
    where
        S: NetworkPayloadStorage<D>,
    {
        let payload_capacity = match self.data.as_ref() {
            TypedData::Dense(data) => data.network_retained_bytes(),
            TypedData::Diagonal(_) => {
                debug_assert!(false, "provider-detached destinations are always dense");
                0
            }
        };
        payload_capacity
            .saturating_add(std::mem::size_of::<TypedData<D, S>>())
            .saturating_add(2 * std::mem::size_of::<usize>())
            .saturating_add(self.layout.charged_retained_bytes())
    }

    /// Validates layout rebinding against the current authority without
    /// consuming this parked destination.
    #[doc(hidden)]
    pub fn can_attach<R>(&self, authority: &Tensor<R, D, S>) -> Result<(), Error> {
        authority.logical_space().rebind_validated(&self.layout)?;
        Ok(())
    }

    /// Rebinds this provider-neutral destination to the current authority's
    /// exact provider allocation after [`Self::can_attach`] succeeds.
    #[doc(hidden)]
    pub fn attach_provider<R>(self, authority: &Tensor<R, D, S>) -> Result<Tensor<R, D, S>, Error> {
        let space = authority.logical_space().rebind_validated(&self.layout)?;
        Ok(Tensor {
            repr: owned_repr(TypedTensorBody::with_shared_payload(space, self.data)),
        })
    }
}

impl<R, D, S> core::fmt::Debug for Tensor<R, D, S>
where
    R: TypedSectorAdmission + core::fmt::Debug,
    S: TensorStorage<D>,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let stored = &self.storage_body().data;
        formatter
            .debug_struct("Tensor")
            .field("codomain", &self.codomain())
            .field("domain", &self.domain())
            // Storage-shaped, deliberately: a compact spectrum payload reports
            // the values it stores, and forcing its dense materialization for a
            // `{:?}` would make a diagnostic the most expensive call on the type.
            .field(
                "elements",
                &match stored.as_ref() {
                    TypedData::Dense(data) => data.len(),
                    TypedData::Diagonal(spectrum) => {
                        spectrum.iter().map(|entry| entry.values.len()).sum()
                    }
                },
            )
            .finish_non_exhaustive()
    }
}

impl<R, D, S> Tensor<R, D, S> {
    /// Identity and retained bytes of the dense payload allocation owned by
    /// this tensor. Network metering uses the identity to avoid charging Arc
    /// aliases twice.
    pub(crate) fn network_owned_payload(&self) -> Option<(usize, usize)>
    where
        S: NetworkPayloadStorage<D>,
    {
        let body = self.storage_body();
        let TypedData::Dense(data) = body.data.as_ref() else {
            return None;
        };
        Some((
            Arc::as_ptr(&body.data) as usize,
            data.network_retained_bytes(),
        ))
    }

    /// Classifies the representation produced after an optional adjoint.
    pub(crate) fn network_reuse_class(&self, adjoint: bool) -> NetworkReuseClass {
        match &self.repr {
            TypedTensorRepr::Owned(body) => match body.data.as_ref() {
                TypedData::Diagonal(_) => NetworkReuseClass::Compact,
                TypedData::Dense(_) if adjoint => NetworkReuseClass::LazyAdjoint,
                TypedData::Dense(_) => NetworkReuseClass::OwnedDense,
            },
            TypedTensorRepr::Adjoint(_) if adjoint => NetworkReuseClass::OwnedDense,
            TypedTensorRepr::Adjoint(_) => NetworkReuseClass::LazyAdjoint,
        }
    }

    /// Matches the metadata produced after an optional adjoint without allocation.
    pub(crate) fn network_input_metadata_matches(
        &self,
        adjoint: bool,
        expected_legs: &[SectorLeg],
        expected_class: NetworkReuseClass,
    ) -> bool
    where
        R: TypedSectorAdmission,
    {
        if self.network_reuse_class(adjoint) != expected_class || self.rank() != expected_legs.len()
        {
            return false;
        }
        (0..self.rank()).all(|axis| {
            let source_axis = if adjoint {
                (axis + self.codomain_rank()) % self.rank()
            } else {
                axis
            };
            let Some(actual) = self.network_source_leg(source_axis) else {
                return false;
            };
            actual == &expected_legs[axis]
        })
    }

    /// The logical leg of source axis `axis` as stored (a domain leg is not
    /// dualised), borrowed so network admission compares legs without
    /// allocating.
    pub(crate) fn network_source_leg(&self, axis: usize) -> Option<&SectorLeg> {
        let homspace = self.logical_space().space().homspace();
        if axis < self.codomain_rank() {
            homspace.codomain().legs().get(axis)
        } else {
            homspace.domain().legs().get(axis - self.codomain_rank())
        }
    }

    pub(super) fn storage_body(&self) -> &Arc<TypedTensorBody<R, D, S>> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => body,
            TypedTensorRepr::Adjoint(view) => &view.parent,
        }
    }

    pub(super) fn logical_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => &body.space,
            TypedTensorRepr::Adjoint(view) => view.logical_space(),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_bound_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        self.logical_space()
    }

    /// Whether the tensor owns a dense payload (neither a lazy adjoint nor a
    /// compact diagonal): the representations `axpby_into` writes into.
    #[cfg(feature = "krylov")]
    pub(crate) fn is_owned_dense(&self) -> bool {
        self.owned_body()
            .is_some_and(|body| matches!(body.data.as_ref(), TypedData::Dense(_)))
    }

    pub(super) fn owned_body(&self) -> Option<&Arc<TypedTensorBody<R, D, S>>> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => Some(body),
            TypedTensorRepr::Adjoint(_) => None,
        }
    }

    /// The rule that owns this tensor's categorical layout.
    #[inline]
    pub fn rule(&self) -> &R {
        self.logical_space().provider()
    }

    /// Number of codomain legs.
    #[inline]
    pub fn codomain_rank(&self) -> usize {
        self.logical_space().space().homspace().codomain().len()
    }

    /// Number of domain legs.
    #[inline]
    pub fn domain_rank(&self) -> usize {
        self.logical_space().space().homspace().domain().len()
    }

    /// Total number of legs.
    #[inline]
    pub fn rank(&self) -> usize {
        self.codomain_rank() + self.domain_rank()
    }

    /// Exact current split and axis order, checked without constructing a
    /// transform operation (whose inline axis storage can spill at high rank).
    ///
    /// Storage-generic so the host and device transform facades cannot drift
    /// on what "identity" means, which is what each of them short-circuits on.
    #[inline]
    pub(super) fn axes_are_identity(&self, codomain_axes: &[usize], domain_axes: &[usize]) -> bool {
        is_current_split(self.logical_space(), codomain_axes, domain_axes)
    }

    /// Layout metadata of one fusion-tree subblock, by its index in
    /// [`Self::subblocks`] order. For the coupled-sector matrix use
    /// [`Self::block`].
    ///
    /// Metadata only: reading an adjoint subblock does not materialize its data.
    pub fn subblock(&self, index: usize) -> Result<BlockRef<'_>, Error> {
        self.logical_space()
            .space()
            .structure()
            .block(index)
            .map_err(Error::from)
    }

    /// The codomain legs, in axis order.
    ///
    /// Allocates: each call builds a fresh `Vec` and clones every leg's
    /// sector table (the provider travels by `Arc` bump). Hold the result
    /// rather than re-calling in a loop.
    pub fn codomain(&self) -> Vec<GradedSpace<R>> {
        self.legs(self.logical_space().space().homspace().codomain())
    }

    /// The domain legs, in axis order.
    ///
    /// Allocates per call, exactly as [`Self::codomain`].
    pub fn domain(&self) -> Vec<GradedSpace<R>> {
        self.legs(self.logical_space().space().homspace().domain())
    }

    fn legs(&self, product: &FusionProductSpace) -> Vec<GradedSpace<R>> {
        product
            .legs()
            .iter()
            .map(|leg| GradedSpace {
                provider: Arc::clone(self.logical_space().provider_arc()),
                leg: leg.clone(),
            })
            .collect()
    }

    /// Number of fusion-tree subblocks: TensorKit `length(fusiontrees(t))`,
    /// not the number of coupled sectors.
    #[inline]
    pub fn subblock_count(&self) -> usize {
        self.logical_space().space().structure().block_count()
    }
}

impl<R, D, S> Tensor<R, D, S> {
    /// An operation's fresh dense result on `space`.
    pub(super) fn published(space: BoundDynamicFusionMapSpace<R>, data: S) -> Self {
        Self {
            repr: owned_repr(TypedTensorBody::dense(space, data)),
        }
    }
}

impl<R, D> Tensor<R, D> {
    pub(super) fn with_data(&self, data: Vec<D>) -> Self {
        Self {
            repr: owned_repr(TypedTensorBody::dense(self.logical_space().clone(), data)),
        }
    }
}

// Generic over storage: the one `adjoint` body applies the compact rule
// on every storage.
impl<R, D, S> Tensor<R, D, S> {
    pub(super) fn with_spectrum(
        &self,
        spectrum: Vec<symtn_matrixalgebra::SectorSpectrum<D>>,
    ) -> Self {
        Self {
            repr: owned_repr(TypedTensorBody::diagonal(
                self.logical_space().clone(),
                spectrum,
            )),
        }
    }

    pub(super) fn with_spectrum_on(
        space: BoundDynamicFusionMapSpace<R>,
        spectrum: Vec<symtn_matrixalgebra::SectorSpectrum<D>>,
    ) -> Self {
        Self {
            repr: owned_repr(TypedTensorBody::diagonal(space, spectrum)),
        }
    }

    pub(super) fn spectrum(&self) -> Option<&[symtn_matrixalgebra::SectorSpectrum<D>]> {
        match self.owned_body()?.data.as_ref() {
            TypedData::Diagonal(spectrum) => Some(spectrum),
            TypedData::Dense(_) => None,
        }
    }

    /// TensorKit `adjoint(::DiagonalTensorMap)`: `d` itself for a real
    /// payload, else the conjugated diagonal. A bond space is its own adjoint
    /// (`codomain == domain`), so this is `O(Σ_c k_c)` with no dense buffer
    /// and no bend, and a real payload shares the body without copying.
    /// [`None`] unless the tensor owns a compact diagonal.
    pub(super) fn compact_adjoint(&self) -> Option<Self>
    where
        D: TensorScalar,
    {
        let spectrum = self.spectrum()?;
        if D::CONJUGATION_IS_IDENTITY {
            return Some(self.clone());
        }
        Some(
            self.with_spectrum(
                spectrum
                    .iter()
                    .map(|entry| symtn_matrixalgebra::SectorSpectrum {
                        sector: entry.sector,
                        values: entry
                            .values
                            .iter()
                            .map(|&value| FactorScalar::adjoint(value))
                            .collect(),
                    })
                    .collect(),
            ),
        )
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// TensorKit `absorb(tdst, tsrc)` (which copies and delegates to
    /// `absorb!`): copies the common per-axis prefix of every shared
    /// fusion-tree block of `source` into a deep copy of `self` (TK takes
    /// the `min` of the two block shapes per axis). Blocks whose key the source
    /// does not carry are untouched, so the caller owns the initialization of
    /// the non-shared region — TK documents the same contract.
    ///
    /// The result keeps `self`'s spaces and dtype. Equal `D` is required by
    /// the signature; widen with [`Self::convert`] first. A compact `source`
    /// is read directly, including its structural zero entries. A compact
    /// receiver is expanded into the returned dense output.
    ///
    /// # Complexity
    ///
    /// One output allocation for owned dense inputs plus `O(min-prefix)`
    /// overwrites per shared block. A lazy input adds one
    /// operation-local logical payload, released with the operation.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] on unequal codomain/domain ranks (TK throws
    /// its `DimensionError` for the same), [`Error::RuleMismatch`] when the
    /// already-admitted layouts carry differing rule-identity stamps, and
    /// [`Error::InvalidArgument`] when corresponding legs differ in duality.
    pub fn absorb(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        source: &Tensor<R, D>,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.absorb_impl(engines, source)
    }

    fn absorb_impl(&self, engines: &mut Engines<'_>, source: &Tensor<R, D>) -> Result<Self, Error> {
        let destination_space = self.logical_space().space();
        let source_space = source.logical_space().space();
        if destination_space.nout() != source_space.nout()
            || destination_space.nin() != source_space.nin()
        {
            return Err(Error::InvalidArgument(format!(
                "Tensor::absorb requires equal codomain/domain ranks, got {}|{} and {}|{}",
                destination_space.nout(),
                destination_space.nin(),
                source_space.nout(),
                source_space.nin()
            )));
        }
        if destination_space.rule_identity() != source_space.rule_identity() {
            return Err(Error::RuleMismatch);
        }
        for (destination_leg, source_leg) in destination_space
            .homspace()
            .codomain()
            .legs()
            .iter()
            .chain(destination_space.homspace().domain().legs())
            .zip(
                source_space
                    .homspace()
                    .codomain()
                    .legs()
                    .iter()
                    .chain(source_space.homspace().domain().legs()),
            )
        {
            if destination_leg.is_dual() != source_leg.is_dual() {
                return Err(Error::InvalidArgument(
                    "Tensor::absorb requires corresponding legs to have equal duality".to_string(),
                ));
            }
        }
        // A lazy input still takes an operation-local dense payload.
        let destination_body = self.materialized_body_uncached(engines)?;
        let source_body = source.materialized_body_uncached(engines)?;
        let mut output = match destination_body.data.as_ref() {
            TypedData::Dense(data) => data.to_vec(),
            TypedData::Diagonal(spectrum) => symtn_matrixalgebra::seam::diagonal_bond_data(
                destination_space,
                spectrum,
                &|value| value,
            )?,
        };
        let source_required_len = source_space.structure().required_len();
        if destination_space.structure().required_len() != output.len()
            || matches!(source_body.data.as_ref(), TypedData::Dense(data)
                if source_required_len != data.len())
        {
            return Err(internal_layout_error(
                "absorb block layout does not cover scalar storage",
            ));
        }
        match source_body.data.as_ref() {
            TypedData::Dense(data) => absorb_mapped(
                destination_space.structure(),
                &mut output,
                source_space.structure(),
                data,
                Ok,
            )?,
            TypedData::Diagonal(spectrum) => absorb_compact_source(
                destination_space.structure(),
                &mut output,
                source_space.structure(),
                spectrum,
            )?,
        }
        Ok(Self {
            repr: owned_repr(TypedTensorBody::dense(self.logical_space().clone(), output)),
        })
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64>,
{
    /// Quantum-dimension-weighted total dimension of every leg, in flat order
    /// (codomain legs first, then domain legs) — TensorKit's `dim(space(t,
    /// i))` per leg.
    /// Contraction planners use it as a size/FLOP proxy.
    ///
    /// The rounding formula is
    /// `Σ_sector round(degeneracy * dim(sector))` per leg, with `dim` read
    /// through the mode's `RigidCoefficientAlgebra::dim` (crate helper
    /// `multiplicity_free_dim`), so there is deliberately no group-specific
    /// branch.
    ///
    /// # Complexity
    ///
    /// `O(Σ_leg sectors)`; allocates the returned `Vec<usize>` only, never a
    /// payload.
    ///
    /// # Errors
    ///
    /// Returns an error when a sector's quantum dimension is not real (its
    /// dimension scalar's `real_dimension()` is `None`).
    pub fn leg_dims(&self) -> Result<Vec<usize>, Error> {
        let hom = self.logical_space().space().homspace();
        let provider = self.logical_space().provider();
        hom.codomain()
            .legs()
            .iter()
            .chain(hom.domain().legs())
            .map(|leg| Self::weighted_leg_dim(provider, leg))
            .collect()
    }

    /// Quantum dimensions are generally irrational (SU(2) `sqrt` products,
    /// anyonic golden ratios), so the per-sector weight is computed in `f64`
    /// and rounded once.
    fn weighted_leg_dim(provider: &R, leg: &SectorLeg) -> Result<usize, Error> {
        leg.sectors()
            .iter()
            .zip(leg.degeneracies())
            .map(|(&sector, &degeneracy)| {
                Ok((degeneracy as f64 * multiplicity_free_dim(provider, sector)?).round() as usize)
            })
            .sum()
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    S: TensorStorage<D>,
{
    /// Reports where the canonical payload lives.
    ///
    /// This is diagnostic metadata only. Arithmetic never dispatches on
    /// placement, and transfers are always explicit and type-changing.
    pub fn placement(&self) -> Placement {
        match self.storage_body().data.as_ref() {
            TypedData::Dense(storage) => storage.placement(),
            TypedData::Diagonal(_) => Placement::Host,
        }
    }
}

// Explicit payload precision conversions.
//
// TensorKit converts with `complex(t)`, `convert(TensorMap{T,…}, t)` and
// `similar(t, T)` + `copy!`, and promotes mixed scalar types implicitly
// (`promote_rule` on `TensorMap`), so a `Float64 -> Float32` `convert` rounds
// silently. symtn keeps mixed payload dtypes a compile error and converts only
// through the explicit `convert::<To>()`, whose sealed pair list marks the two
// lossy narrowings. There are deliberately no `From` impls.
//
// Every storage converts through `ConvertExec`; this is the Host body.
impl<R, D> Tensor<R, D>
where
    D: TensorScalar + FactorScalar,
{
    /// Converts the payload elementwise into an owned tensor.
    ///
    /// * Owned dense or compact diagonal: one pass into one new payload of
    ///   the same form.
    /// * Lazy adjoint (always of a dense parent; see
    ///   `TypedAdjointView::new`): materialized in the source dtype,
    ///   then converted — an operation-local source-sized buffer plus the
    ///   output. Why not a lazy view over a converted parent: several
    ///   operations (`diagview`, the
    ///   `permute_into` source, the device path after `place`) reject
    ///   lazy adjoints, so a lazy
    ///   result would accept less than the owned one `to_c64` always
    ///   returned. Why not one fused pass: `materialize_adjoint_data_dyn` has
    ///   no mapped variant, and adding one would duplicate its block walk.
    pub(super) fn convert_payload<E>(
        &self,
        engines: &mut Engines<'_>,
        convert: impl Fn(D) -> E,
    ) -> Result<Tensor<R, E>, Error> {
        let body = self
            .materialized_body_uncached(engines)?
            .convert_payload(convert);
        Ok(Tensor {
            repr: TypedTensorRepr::Owned(body),
        })
    }
}

impl<R, D: Copy> TypedTensorBody<R, D> {
    fn convert_payload<E>(&self, convert: impl Fn(D) -> E) -> Arc<TypedTensorBody<R, E>> {
        let data = match self.data.as_ref() {
            TypedData::Dense(values) => {
                let values: Vec<E> = values.iter().map(|&value| convert(value)).collect();
                TypedData::Dense(values.into())
            }
            TypedData::Diagonal(spectrum) => {
                TypedData::Diagonal(map_spectrum_dtype(spectrum, convert))
            }
        };
        Arc::new(TypedTensorBody::new(self.space.clone(), data))
    }
}

/// An elementwise payload dtype conversion accepted by [`Tensor::convert`].
///
/// Implemented for exactly these pairs:
///
/// | from | to | loss |
/// |---|---|---|
/// | every payload dtype | itself | exact, an owned copy |
/// | `f32` | `f64`, `Complex32`, `Complex64` | exact |
/// | `f64` | `Complex64` | exact |
/// | `Complex32` | `Complex64` | exact |
/// | `f64` | `f32` | **lossy** |
/// | `Complex64` | `Complex32` | **lossy**, componentwise |
///
/// A lossy entry is `value as f32`: IEEE 754 round to nearest, ties to even.
/// A finite value whose rounding exceeds `f32::MAX` in magnitude becomes
/// `±inf`; a tiny value rounds to the nearest `f32` subnormal or `±0` (no
/// flush to zero); `±0` and `±inf` keep their sign; NaN stays NaN (Rust does
/// not promise its payload bits). An exact entry represents every source
/// value, including subnormals, `±0`, `±inf` and NaN; a real source gets a
/// zero imaginary part. There is no complex -> real pair (TensorKit's
/// `real(t)` discards data; it is not a precision change).
///
/// Sealed: the pairs above are the whole contract. [`TensorScalar`] implies
/// two of them for a generic `D`, from `D::Real` to `D` and to itself, so
/// `s.convert::<D>(cx)` brings a real spectrum to any payload dtype.
pub trait PayloadConversion<To>: Copy + typed_payload_conversion_private::Sealed<To> {
    #[doc(hidden)]
    fn convert_value(self, _: ExecToken) -> To;
}

mod typed_payload_conversion_private {
    pub trait Sealed<To> {}
}

macro_rules! payload_conversion {
    ($($from:ty => $to:ty, |$value:ident| $body:expr;)*) => {$(
        impl typed_payload_conversion_private::Sealed<$to> for $from {}
        impl PayloadConversion<$to> for $from {
            fn convert_value(self, _: ExecToken) -> $to {
                let $value = self;
                $body
            }
        }
    )*};
}

payload_conversion! {
    f32 => f32, |value| value;
    f64 => f64, |value| value;
    Complex32 => Complex32, |value| value;
    Complex64 => Complex64, |value| value;
    f32 => f64, |value| f64::from(value);
    f32 => Complex32, |value| Complex32::new(value, 0.0);
    f32 => Complex64, |value| Complex64::new(f64::from(value), 0.0);
    f64 => Complex64, |value| Complex64::new(value, 0.0);
    Complex32 => Complex64, |value| Complex64::new(f64::from(value.re), f64::from(value.im));
    f64 => f32, |value| value as f32;
    Complex64 => Complex32, |value| Complex32::new(value.re as f32, value.im as f32);
}

impl<R, D, S> Tensor<R, D, S> {
    /// Converts the payload dtype elementwise (TensorKit
    /// `convert(TensorMap{T}, t)` and `complex(t)`). The accepted pairs, and
    /// which of them are lossy, are listed on [`PayloadConversion`].
    ///
    /// Spaces, block structure, gauge and the provider are unchanged, and
    /// the result is always owned. Dense and compact diagonal storage keep
    /// their form: one pass and one payload-sized allocation (a compact
    /// diagonal allocates the per-sector spectra its form holds). A lazy
    /// adjoint of a compact diagonal becomes the owned compact diagonal its
    /// multiplicity-free `adjoint` would be; a dense lazy adjoint is
    /// materialized in the source dtype and then converted, which is two
    /// payload-sized allocations (the operation-local materialization and the
    /// output).
    ///
    /// Every storage converts where its payload lives, into the same storage
    /// holding `To`:
    ///
    /// * `CudaStorage`: one device cast (tenferro `cast_read`) into one new
    ///   device buffer; nothing crosses the host boundary. A lazy adjoint is
    ///   first materialized on the device.
    /// * `Mixed`: each part where it lives (the Host part as above, each
    ///   device part as on `CudaStorage`); the residency is kept.
    /// * `Tracked`: one recorded tenferro `Convert`, whose derivative is the
    ///   conversion's own (a real-to-complex conversion's cotangent is the
    ///   real part of the complex one).
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(
    ///     U1,
    ///     [(charge(0), 1), (charge(1), 2)],
    /// )?;
    /// let single: Tensor<_, f32> = Tensor::rand_with_seed(engine, [&v], [&v], 7)?;
    /// let double = single.convert::<f64>(engine)?;
    /// assert_eq!(double.convert::<f32>(engine)?.dense_data()?, single.dense_data()?);
    ///
    /// let widened = double.convert::<Complex64>(engine)?;
    /// // The real part round-trips exactly; the imaginary part is zero.
    /// assert_eq!(widened.real(engine)?.dense_data()?, double.dense_data()?);
    /// assert_eq!(widened.imag(engine)?.norm(engine)?, 0.0);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// Mixing payload dtypes stays a compile error; nothing converts
    /// implicitly:
    ///
    /// ```compile_fail
    /// use symtn::sector::U1;
    /// use symtn::Tensor;
    ///
    /// fn mixed(engine: &mut dyn symtn::Engine, a: &Tensor<U1, f32>, b: &Tensor<U1, f64>) {
    ///     let _ = a.axpby(engine, 1.0, b, 1.0);
    /// }
    /// ```
    ///
    /// and there is no `From`/`Into` between payload dtypes:
    ///
    /// ```compile_fail
    /// use symtn::sector::U1;
    /// use symtn::Tensor;
    ///
    /// fn into(a: Tensor<U1, f32>) -> Tensor<U1, f64> {
    ///     a.into()
    /// }
    /// ```
    ///
    /// nor a complex -> real conversion:
    ///
    /// ```compile_fail
    /// use num_complex::Complex64;
    /// use symtn::sector::U1;
    /// use symtn::Tensor;
    ///
    /// fn real(engine: &mut dyn symtn::Engine, a: &Tensor<U1, Complex64>) -> Tensor<U1, f64> {
    ///     a.convert::<f64>(engine)
    /// }
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn convert<To>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<Tensor<R, To, <S as ConvertExec<R, D, To>>::Output>, Error>
    where
        D: PayloadConversion<To>,
        S: ConvertExec<R, D, To>,
    {
        S::convert(EXEC, &mut cx.engines(), self)
    }
}

/// The [`Tensor::convert`] kernel for one storage: the same pairs and
/// elements on every storage, into the same storage holding `To`.
#[doc(hidden)]
pub trait ConvertExec<R, D, To>: TypedStorage<R, D> {
    /// The storage of the converted tensor.
    type Output: TypedStorage<R, To>;

    /// `t` converted elementwise, owned, on `t`'s logical space.
    fn convert(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Tensor<R, To, Self::Output>, Error>;
}

impl<R, D, To: 'static> ConvertExec<R, D, To> for Vec<D>
where
    D: TensorScalar + FactorScalar + PayloadConversion<To>,
{
    type Output = Vec<To>;

    fn convert(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
    ) -> Result<Tensor<R, To>, Error> {
        t.convert_payload(engines, |value| value.convert_value(EXEC))
    }
}

/// Whether `codomain_axes` and `domain_axes` are the split and axis order
/// `space` has, for tensors and stacks alike.
#[inline]
pub(in crate::typed) fn is_current_split<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    codomain_axes: &[usize],
    domain_axes: &[usize],
) -> bool {
    let homspace = space.space().homspace();
    let codomain_rank = homspace.codomain().len();
    let rank = codomain_rank + homspace.domain().len();
    codomain_axes.iter().copied().eq(0..codomain_rank)
        && domain_axes.iter().copied().eq(codomain_rank..rank)
}
