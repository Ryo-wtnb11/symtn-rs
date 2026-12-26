use super::*;

/// The one bound generic code over a fusion rule names: for
/// `R: TensorRule<D>`, every Host [`TensorMap`]`<R, D>` and [`GradedSpace`]`<R>`
/// operation that dispatches on the rule's admission mode (construction,
/// contraction, trace, twist, flip, products, unit legs and truncation) is
/// available, with errors of type [`Error`].
///
/// It holds for every rule, multiplicity-free or checked Generic, that has all
/// the bundled capabilities, including canonical-unit admission
/// ([`CanonicalUnitFusionRule`], or
/// [`CheckedCanonicalUnitFusionRule`]
/// for a checked Generic rule); an adapted rule whose codec uses
/// [`UncertifiedUnitAdmission`](crate::sector::UncertifiedUnitAdmission)
/// does not. It is blanket-implemented from the crate's sealed mode traits, so
/// it cannot be implemented by hand and adds no operation of its own.
/// Operations that need a capability beyond the mode keep their own bounds:
/// factorizations need `D: FactorizationScalar`,
/// [`TensorMap::convert`] needs `D: PayloadConversion<To>`, and
/// [`TensorMap::to_physical_dense`] needs a multiplicity-free rule with a
/// [`PhysicalFusionBasis`].
///
/// The payload must hold the rule's coefficients: a rule with `f64` symbols
/// satisfies the bound for every `D`, a multiplicity-free rule with `Complex64`
/// symbols (Fibonacci, Ising and the other tables) for `D = Complex64`. A
/// checked Generic rule needs `f64` symbols. The bound admits the operation's
/// types, not its categorical requirements: a trace or contraction that needs
/// symmetric braiding still returns its typed error for an anyonic rule.
///
/// `R: TensorRule<D>` does not imply `R: TensorRule<D::Real>`: generic code
/// that composes two spectra (real tensors) names that bound as well.
///
/// ```
/// use symtn::sector::{charge, LieGroupFusionRule, U1FusionRule};
/// use symtn::{Error, ExecContext, GradedSpace, TensorMap};
/// use symtn::bounds::{FactorizationScalar, TensorRule};
///
/// /// `‖t − U·S·V‖` for the compact SVD of `t` split after its first leg.
/// fn svd_residual<R, D>(
///     cx: &mut (impl ExecContext + ?Sized),
///     t: &TensorMap<R, D>,
/// ) -> Result<f64, Error>
/// where
///     R: TensorRule<D>,
///     D: FactorizationScalar,
/// {
///     let f = t.svd_compact(cx, &[0], &[1])?;
///     // The spectrum has the payload's real dtype.
///     let s = f.s.convert::<D>(cx)?;
///     let rebuilt = f.u.compose(cx, &s)?.compose(cx, &f.vh)?;
///     // The norm has the payload's real dtype; widen it for one return type.
///     let residual = rebuilt.axpby(cx, D::from_real(1.0), t, D::from_real(-1.0))?.norm(cx)?;
///     Ok(residual.into())
/// }
///
/// let engine = &mut symtn::CpuEngine::serial();
/// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
/// let t: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v], [&v], 1)?;
/// assert!(svd_residual(engine, &t)? < 1e-12);
///
/// // A checked Generic rule satisfies the same bound.
/// fn generic_over<R: TensorRule<f64>>() {}
/// generic_over::<LieGroupFusionRule>();
///
/// // A table category does at `Complex64`.
/// use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory};
/// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;
/// fn complex_over<R: TensorRule<symtn::Complex64>>() {}
/// complex_over::<Table>();
/// # Ok::<(), symtn::Error>(())
/// ```
pub trait TensorRule<D: TensorScalar>:
    Sized
    + TypedSectorAdmission<
        Mode: FusionMode<Self>
                  + TypedTensorRootDispatch<Self>
                  + TypedTensorConstructionDispatch<Self, D>
                  + TypedTensorContractDispatch<Self, D>
                  + TypedTensorTraceDispatch<Self, D>
                  + TypedTensorTwistDispatch<Self, D>
                  + TypedTensorFlipDispatch<Self, D>
                  + TypedTensorProductDispatch<Self, D>
                  + TypedTensorUnitDispatch<Self, D>
                  + TypedTruncationDispatch<Self>,
    >
{
}

impl<R, D> TensorRule<D> for R
where
    D: TensorScalar,
    R: TypedSectorAdmission<
        Mode: FusionMode<R>
                  + TypedTensorRootDispatch<R>
                  + TypedTensorConstructionDispatch<R, D>
                  + TypedTensorContractDispatch<R, D>
                  + TypedTensorTraceDispatch<R, D>
                  + TypedTensorTwistDispatch<R, D>
                  + TypedTensorFlipDispatch<R, D>
                  + TypedTensorProductDispatch<R, D>
                  + TypedTensorUnitDispatch<R, D>
                  + TypedTruncationDispatch<R>,
    >,
{
}

/// Tensor-side layout admission selected by a provider-owned mode.
#[doc(hidden)]
pub trait TypedTensorModeDispatch<R>: typed_admission_private::Sealed
where
    R: TypedSectorAdmission,
{
    /// Preserves a provider-side admission error.
    fn map_provider_error(_: ExecToken, error: R::Error) -> Error;

    /// The provider's fusion style, which selects TensorKit's
    /// `UniqueFusion` whole-buffer reductions.
    #[doc(hidden)]
    fn fusion_style(_: ExecToken, provider: &R) -> symtn_core::FusionStyleKind;

    /// The provider's braiding style, which admits contraction and selects
    /// the twist/flip early returns.
    #[doc(hidden)]
    fn braiding_style(_: ExecToken, provider: &R) -> symtn_core::BraidingStyleKind;

    /// TensorKit `blockdim(P, c)` for every coupled sector `c` of the product
    /// space `product`: the core fold's nonzero reduced dimensions, with the
    /// empty product as the unit space.
    #[doc(hidden)]
    fn coupled_block_dimensions(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<std::collections::BTreeMap<SectorId, usize>, Error>;

    /// [`Self::coupled_block_dimensions`] before the facade mapping: the
    /// mode's core fold entry with its provider and overflow errors kept
    /// apart, for a caller that reports overflow in its own terms.
    #[doc(hidden)]
    fn coupled_block_dimensions_structure(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<
        std::collections::BTreeMap<SectorId, usize>,
        CheckedGenericStructureError<<R as TypedSectorAdmission>::Error>,
    >;

    /// The provider's position of `sector` in TensorKit's sector order.
    #[doc(hidden)]
    fn sector_order_key(_: ExecToken, provider: &R, sector: SectorId)
        -> symtn_core::SectorOrderKey;
}

/// Tensor-side root construction selected by a provider-owned mode.
#[doc(hidden)]
pub trait TypedTensorRootDispatch<R>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
{
    /// Builds one fully admitted root while retaining `provider`.
    fn build_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    /// Derives the final HomSpace before the existing root admission, in one epoch.
    fn build_root_with(
        _: ExecToken,
        provider: Arc<R>,
        build_homspace: impl FnOnce() -> Result<FusionTreeHomSpace, Error>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;
}

/// Tensor-side construction gate for payload/provider coefficient pairs.
#[doc(hidden)]
pub trait TypedTensorConstructionDispatch<R, D>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// Builds one fully admitted root while retaining `provider`.
    fn build_construction_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;
}

/// Tensor-side tree-transform execution selected by a provider-owned mode.
///
/// ```
/// use symtn::sector::{
///     CheckedGenericAdmissionMode, CheckedGenericRigidSymbols, TypedSectorAdmission,
/// };
/// use symtn::TensorMap;
///
/// fn checked_transpose<R>(engine: &mut dyn symtn::Engine, tensor: &TensorMap<R, f64>)
/// where
///     R: TypedSectorAdmission<
///             Error = <R as symtn::sector::CheckedGenericFusion>::Error,
///             Mode = CheckedGenericAdmissionMode,
///         > + CheckedGenericRigidSymbols<Scalar = f64>,
/// {
///     let _ = tensor.transpose(engine, &[1], &[0]);
/// }
/// ```
#[doc(hidden)]
pub trait TypedTensorTransformDispatch<R, D>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// `operation` (a rank-(1,1) leg swap or braid) applied to the compact
    /// `spectrum` of `tensor` in one staging: the committed destination and
    /// either the spectrum carried through the resolved single-term square
    /// bijection, or (when that proof or `require_representable` fails) the
    /// dense replay of the densified spectrum with the same structure.
    fn transform_bond_spectrum(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
        operation: &TreeTransformOperation,
        require_representable: bool,
    ) -> Result<BondTransform<R, D>, Error>;

    /// The lazy adjoint of the transformed parent for a lazy-adjoint input,
    /// else `None`. The method is where a mode discharges
    /// [`TypedAdjointSpace`]; the default `None` is for a mode that cannot
    /// hold a lazy adjoint.
    fn try_lazy_adjoint_transform<S: TransformExec<R, D>>(
        _: ExecToken,
        _engines: &mut Engines<'_>,
        _tensor: &TensorMap<R, D, S>,
        _operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, D, S>>, Error> {
        Ok(None)
    }

    /// Transforms the owned dense payload of `tensor` (a compact diagonal
    /// densified) into a fresh destination payload of its storage. A lazy
    /// adjoint never reaches it: `try_lazy_adjoint_transform` takes it first.
    fn transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    /// [`Self::transform`] of every member of `stack` in one staging and one
    /// replay: the space of a member and the payload of all.
    fn transform_members<S: TransformExec<R, D> + StackExec<D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    /// The space [`Self::transform`] publishes for `operation` of an owned
    /// dense payload stored on `source`: the same staging, from the same
    /// plan cache, committed without a replay, for a storage that records
    /// the transform and runs it later (tracked).
    #[cfg(feature = "autodiff")]
    fn transformed_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    /// The Host payload `operation` writes for `payload`, stored on
    /// `source`, onto `target`, the space [`Self::transformed_space`]
    /// published: as [`Self::transform_into`] does it, so a transformer
    /// resident for the three replays without staging.
    #[cfg(feature = "autodiff")]
    fn transform_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        operation: &TreeTransformOperation,
    ) -> Result<Vec<D>, Error>;

    /// `destination = alpha · operation(source) + beta · destination` for a
    /// `source` of any representation (a lazy adjoint read through its
    /// parent's storage, a compact diagonal through its bond structure) and a
    /// `destination` that passed [`destination_precheck`]: one lease,
    /// [`Self::transform`]'s staging, the staged space against the
    /// destination's, the destination's length and ownership, the storage's
    /// write, then the same commit. A mode with an exact-layout memo offers it
    /// the borrowed request of an owned dense source through
    /// `exact_layout_probe` before `operation` builds the owned one.
    #[allow(clippy::too_many_arguments)]
    fn transform_into<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
        operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
        exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    ) -> Result<(), Error>;
}

/// The committed destination of a compact rank-(1,1) transform and its
/// payload.
///
/// Internal and unstable despite being public for the dispatch traits.
#[doc(hidden)]
pub struct BondTransform<R, D> {
    pub destination: BoundDynamicFusionMapSpace<R>,
    pub output: BondOutput<D>,
}

impl<R, D> core::fmt::Debug for BondTransform<R, D> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("BondTransform")
            .finish_non_exhaustive()
    }
}

/// A compact rank-(1,1) transform's payload: the carried spectrum, or the
/// dense replay of the densified spectrum when the bijection proof declined.
///
/// Internal and unstable despite being public for the dispatch traits.
#[doc(hidden)]
#[derive(Debug)]
pub enum BondOutput<D> {
    Spectrum(Vec<symtn_matrixalgebra::SectorSpectrum<D>>),
    Dense(Vec<D>),
}

pub(super) trait MultiplicityFreeTransformExecution<R>: TensorScalar
where
    R: TypedSectorAdmission,
{
    fn transform_bond_spectrum(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self>,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<Self>],
        operation: &TreeTransformOperation,
        require_representable: bool,
    ) -> Result<BondTransform<R, Self>, Error>;

    fn try_lazy_adjoint<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self, S>,
        operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, Self, S>>, Error>;

    fn transform<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    fn transform_members<S: TransformExec<R, Self> + StackExec<Self>>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, Self, S>,
        operation: &TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    #[cfg(feature = "autodiff")]
    fn transform_payload(
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[Self],
        operation: &TreeTransformOperation,
    ) -> Result<Vec<Self>, Error>;

    #[allow(clippy::too_many_arguments)]
    fn transform_into<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        source: &TensorMap<R, Self, S>,
        destination: &mut TensorMap<R, Self, S>,
        alpha: Self,
        beta: Self,
        operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
        exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    ) -> Result<(), Error>;
}

pub(super) trait MultiplicityFreeContractExecution<R: TypedSectorAdmission>:
    TensorScalar
{
    fn contract<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    #[allow(clippy::too_many_arguments)]
    fn contract_into<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, Self, S>,
        alpha: Self,
        beta: Self,
    ) -> Result<(), Error>;

    fn compose<S: ContractExec<R, Self>>(
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, Self, S>,
        rhs: &TensorMap<R, Self, S>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    #[cfg(feature = "autodiff")]
    fn contracted_space(
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        engines: &mut Engines<'_>,
        operands: [PayloadOperand<'_, R, Self>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<Vec<Self>, Error>;
}

/// One stored payload a recorded contraction reads: its space, whether it
/// is read as its (lazy) adjoint, and its elements.
#[cfg(feature = "autodiff")]
pub(super) type PayloadOperand<'a, R, D> = (&'a BoundDynamicFusionMapSpace<R>, bool, &'a [D]);

/// A twist or Z-isomorphism coefficient (θ, χ) acting on payload `D`: the
/// provider's own categorical scalar, so a complex-symbol rule's θ is never
/// narrowed to `f64`.
///
/// Why a bound on the coefficient rather than `D: RecouplingCoefficientAction<C>`
/// at each call site: bounds on an associated type are implied wherever the
/// dispatch trait is, so generic callers of `twist`/`flip` keep naming only
/// `R::Mode: TypedTensorTwistDispatch<R, D>`.
#[doc(hidden)]
pub trait TwistCoefficient<D>: CategoricalScalar + Copy + PartialEq {
    /// This coefficient as a payload scalar.
    fn as_data(self) -> D;
}

impl<C, D> TwistCoefficient<D> for C
where
    C: CategoricalScalar + Copy + PartialEq,
    D: RecouplingCoefficientAction<C>,
{
    #[inline]
    fn as_data(self) -> D {
        D::coefficient_as_data(self)
    }
}

/// Ribbon-twist execution selected by the admitted provider mode.
#[doc(hidden)]
pub trait TypedTensorTwistDispatch<R, D>: TypedSpaceModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// The coefficient type of θ: the provider's categorical scalar
    /// (TensorKit `braidingscalartype`).
    type Coeff: TwistCoefficient<D>;

    /// θ of every sector that `legs` carry in `structure`'s fusion-tree
    /// blocks, or `None` when every one of them is one. Every fallible
    /// provider query happens here, so scaling by the returned values never
    /// fails on the provider.
    fn twist_values<'a>(
        _: ExecToken,
        provider: &'a R,
        structure: &symtn_core::BlockStructure,
        codomain_rank: usize,
        legs: &[usize],
    ) -> Result<Option<impl Fn(SectorId) -> Self::Coeff + 'a>, Error>;
}

/// Z-isomorphism execution selected by the admitted provider mode.
#[doc(hidden)]
pub trait TypedTensorFlipDispatch<R, D>: TypedAdjointSpace<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// The coefficient type of (χ, θ): the provider's categorical scalar
    /// (TensorKit `sectorscalartype`).
    type Coeff: TwistCoefficient<D>;

    /// The admitted space of `homspace`, bound to `space`'s provider.
    fn root(
        _: ExecToken,
        space: &BoundDynamicFusionMapSpace<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    /// (χ, θ) of every sector the flip `occurrences` carry in `structure`'s
    /// fusion-tree blocks, with every fallible provider query made here.
    fn pivotal_values<'a>(
        _: ExecToken,
        provider: &'a R,
        structure: &symtn_core::BlockStructure,
        codomain_rank: usize,
        occurrences: &[(usize, bool)],
    ) -> Result<impl Fn(SectorId) -> (Self::Coeff, Self::Coeff) + 'a, Error>;
}

/// Tensor-product execution selected by a provider-owned mode.
#[doc(hidden)]
pub trait TypedTensorProductDispatch<R, D>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// Executes the F-only product of two owned dense payloads.
    fn product(
        _: ExecToken,
        lhs_space: &BoundDynamicFusionMapSpace<R>,
        lhs_data: &[D],
        rhs_space: &BoundDynamicFusionMapSpace<R>,
        rhs_data: &[D],
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), Error>;
}

/// Contraction execution selected by a provider-owned mode.
///
/// Why a transform supertrait: the shared bodies call the mode-free compact
/// arms, whose reordered `t · D` / `D · t` result is laid out by one
/// [`TensorMap::permute`]-style tree transform. Why twist and adjoint
/// supertraits: a contraction's pullback (TensorKit's `tensorcontract!`
/// rule) contracts the cotangent against the twisted adjoint of an operand,
/// and both already belong to every contracting mode.
#[doc(hidden)]
pub trait TypedTensorContractDispatch<R, D>:
    TypedTensorTransformDispatch<R, D> + TypedTensorTwistDispatch<R, D> + TypedAdjointSpace<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// Contracts two operands, a lazy adjoint read through its parent's
    /// payload, into a fresh destination payload of their storage: the
    /// staging, the storage's planner capabilities, its kernel, the commit.
    /// With `planar`, the planar contraction over those admitted orders
    /// ([`TensorMap::planar_contract`]) instead of the ordinary one.
    fn contract<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    /// `destination = alpha · contract(lhs, rhs) + beta · destination` on
    /// the dense route (a lazy adjoint read through its parent's payload, a
    /// compact operand densified) for a `destination` that passed
    /// [`destination_precheck`]: a multiplicity-free route resident for the
    /// destination's space is replayed without staging; otherwise
    /// [`Self::contract`]'s staging and the staged space against the
    /// destination's. Then [`destination_storage_mut`], planning and the
    /// storage's write on the engine's context, and the same commit.
    #[allow(clippy::too_many_arguments)]
    fn contract_into<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error>;

    /// Composes two operands, a lazy adjoint read through its parent's
    /// payload, into a fresh destination payload of their storage.
    fn compose<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    /// What a recorded contraction keeps for its executor: the checked
    /// Generic route, which no cache keeps, so the executor replays it
    /// without staging or planning; nothing in multiplicity-free mode, whose
    /// executor probes the resident route cache.
    #[cfg(feature = "autodiff")]
    type ContractRoute: Clone + Send + Sync + 'static;

    /// The space [`Self::contract`] or [`Self::compose`] publishes for
    /// `request` of owned operands on `lhs` and `rhs`, and the route it
    /// planned: the same staging and planning, from the same plan cache,
    /// committed without a replay, for a storage that records the
    /// contraction and runs it later (tracked).
    #[cfg(feature = "autodiff")]
    #[allow(clippy::type_complexity)]
    fn contracted_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Self::ContractRoute), Error>;

    /// The Host payload [`Self::contract`] (with `spec`) or [`Self::compose`]
    /// (without) writes for two stored payloads on `target`, the space
    /// [`Self::contracted_space`] published for the request: a checked
    /// Generic `route`, the one that call planned, is replayed on the
    /// borrowed payloads; otherwise the contraction runs as `contract_into`
    /// does into `target`.
    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        _: ExecToken,
        engines: &mut Engines<'_>,
        operands: [PayloadOperand<'_, R, D>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
        route: Option<&Self::ContractRoute>,
    ) -> Result<Vec<D>, Error>;
}

/// Partial categorical trace execution selected by provider-owned mode.
#[doc(hidden)]
#[allow(private_bounds)]
pub trait TypedTensorTraceDispatch<R, D>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// Stages the destination of `source`'s admitted trace (read through its
    /// storage body) and runs the one owned trace into it: the compile, the
    /// storage's [`TraceExec::trace_owned`] kernel — given the compact arm's
    /// answer for a single-scalar destination (a compact spectrum) — then
    /// the commit.
    fn trace<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>;

    /// `destination = alpha · trace + beta · destination` for a
    /// `destination` that passed [`destination_precheck`]:
    /// [`Self::trace`]'s staging, the staged space against the
    /// destination's (HomSpace before the pair duality, then the layout),
    /// [`destination_storage_mut`], the storage's
    /// [`TraceExec::trace_into`] kernel, then the same commit.
    #[allow(clippy::too_many_arguments)]
    fn trace_into<S: TraceExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error>;

    /// The space [`Self::trace`] publishes for an owned dense payload
    /// stored on `source`: the same staging and compile, committed without
    /// a replay, for a storage that records the trace and runs it later
    /// (tracked).
    #[cfg(feature = "autodiff")]
    fn traced_space(
        _: ExecToken,
        source: &BoundDynamicFusionMapSpace<R>,
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>;

    /// The Host payload the trace writes for `payload`, stored on `source`,
    /// onto `target`, the space [`Self::traced_space`] published: the
    /// compiled trace resident for the three replays without staging;
    /// otherwise as [`Self::trace_into`] stages it against `target`.
    #[cfg(feature = "autodiff")]
    #[allow(clippy::too_many_arguments)]
    fn trace_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<Vec<D>, Error>;
}

mod typed_admission_private {
    use super::{CheckedGenericAdmissionMode, MultiplicityFreeAdmissionMode};

    pub trait Sealed {}

    impl Sealed for MultiplicityFreeAdmissionMode {}
    impl Sealed for CheckedGenericAdmissionMode {}
}

#[doc(hidden)]
pub trait TypedSpaceModeDispatch<R>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
{
    fn vacuum(_: ExecToken, provider: &R) -> SectorId;
    fn dim(_: ExecToken, provider: &R, sector: SectorId) -> Result<f64, Error>;
}

/// The bond-truncation decision, selected by a provider-owned mode.
///
/// Both arms call `symtn_matrixalgebra::seam::decide_bond_truncation`, the one
/// adapter over `select_truncation` that supplies the quantum-dimension weight
/// and TensorKit's sector order. `spectra` holds the values of `members`
/// members one after another in every sector.
#[doc(hidden)]
pub trait TypedTruncationDispatch<R>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
{
    fn decide_bond_truncation<V>(
        _: ExecToken,
        provider: &R,
        spectra: &[symtn_matrixalgebra::SectorSpectrum<V>],
        members: usize,
        truncation: &Truncation,
    ) -> Result<symtn_matrixalgebra::seam::BondTruncation, Error>
    where
        V: SpectrumMagnitude;
}

/// The one coefficient step `adjoint` needs from a mode: the lazy-adjoint
/// space pair (`symtn_tensors::LazyAdjointSpace::new`) with its error in the
/// facade's type. Implemented for every mode that has both, so `adjoint` and
/// the operations built on it are one body for every mode.
#[doc(hidden)]
pub trait TypedAdjointSpace<R>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
{
    fn lazy_adjoint(
        _: ExecToken,
        parent: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<symtn_tensors::LazyAdjointSpace<R>, Error>;
}

impl<R, M> TypedAdjointSpace<R> for M
where
    R: TypedSectorAdmission,
    M: TypedTensorModeDispatch<R> + symtn_tensors::CoefficientAlgebra<R>,
    Error: From<<M as symtn_tensors::CoefficientAlgebra<R>>::Error>,
{
    fn lazy_adjoint(
        _: ExecToken,
        parent: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<symtn_tensors::LazyAdjointSpace<R>, Error> {
        symtn_tensors::LazyAdjointSpace::new::<M>(parent.clone()).map_err(Into::into)
    }
}

/// Canonical-unit leg execution selected by the admitted provider mode.
#[doc(hidden)]
pub trait TypedTensorUnitDispatch<R, D>: TypedTensorModeDispatch<R>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    fn insert_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        insertion: UnitLegInsertion,
    ) -> Result<TensorMap<R, D>, Error>;

    fn remove_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        axis: usize,
    ) -> Result<TensorMap<R, D>, Error>;
}

impl<R, D> TypedTensorUnitDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec
        + CanonicalUnitFusionRule,
    D: TensorScalar,
{
    fn insert_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        insertion: UnitLegInsertion,
    ) -> Result<TensorMap<R, D>, Error> {
        tensor.insert_unit_multiplicity_free(engines, insertion)
    }

    fn remove_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        axis: usize,
    ) -> Result<TensorMap<R, D>, Error> {
        tensor.remove_unit_multiplicity_free(engines, axis)
    }
}

impl<R, D> TypedTensorUnitDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedCanonicalUnitFusionRule,
    D: TensorScalar,
{
    fn insert_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        insertion: UnitLegInsertion,
    ) -> Result<TensorMap<R, D>, Error> {
        generic_insert_unit(engines, tensor, insertion)
    }

    fn remove_unit(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        axis: usize,
    ) -> Result<TensorMap<R, D>, Error> {
        generic_remove_unit(engines, tensor, axis)
    }
}
