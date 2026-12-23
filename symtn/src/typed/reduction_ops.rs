use super::*;
use std::ops::Range;
use symtn_operations::host_pool::vector_region;

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
    S: ScalarExec<R, D>,
{
    /// The single element of a rank-0 (scalar) tensor, e.g. the result of
    /// contracting every leg — TensorKit `scalar` (an empty payload reads
    /// as zero there too).
    ///
    /// Returns `D` directly on Host storage: the value is the sum of the
    /// coupled payload. A lazy adjoint is materialized operation-locally; a
    /// rank-0 payload holds at most one value per coupled sector. On tracked
    /// storage (feature `autodiff`) the value is recorded and returned as an
    /// `AdScalar<D>`: the element of a `D` tensor is a `D`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] on a tensor with legs.
    pub fn scalar(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<S::Inner, Error> {
        let engines = &mut cx.engines();
        self.scalar_impl(engines)
    }

    fn scalar_impl(&self, engines: &mut Engines<'_>) -> Result<S::Inner, Error> {
        if self.rank() != 0 {
            return Err(Error::InvalidArgument(format!(
                "scalar() requires a rank-0 tensor, got rank {}",
                self.rank()
            )));
        }
        admit_host_engine(engines)?;
        S::dense_scalar(engines, EXEC, self)
    }
}

/// The value of a rank-0 payload: its at most one element, summed so the
/// empty payload reads as zero.
pub(super) fn rank0_value<D: TensorScalar>(data: &[D]) -> D {
    data.iter()
        .fold(D::from_real(0.0), |acc, &value| acc + value)
}

/// The quantum-dimension-weighted inner product of two compact spectra,
/// `Σ_c dim(c) * Σ_i conj(a_i) b_i` in `D` — the dense reduction with the
/// zeros left out, since a bond space's dense form is zero off the per-sector
/// diagonal.
fn compact_inner<D, E>(
    lhs: &[symtn_matrixalgebra::SectorSpectrum<D>],
    rhs: &[symtn_matrixalgebra::SectorSpectrum<D>],
    weight_of: impl FnMut(SectorId) -> Result<f64, E>,
) -> Result<D, E>
where
    D: TensorScalar,
    E: From<Error>,
{
    let pairs = || lhs.iter().zip(rhs);
    if lhs.len() != rhs.len()
        || pairs().any(|(l, r)| l.sector != r.sector || l.values.len() != r.values.len())
    {
        return Err(spectra_disagree().into());
    }
    weighted_sum(
        pairs().map(|(l, r)| (l.sector, conj_dot(&l.values, &r.values))),
        weight_of,
    )
}

/// The largest stored magnitude of a compact spectrum, as [`max_abs`].
fn spectrum_max_abs<D: TensorScalar>(
    spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
) -> <D as FactorScalar>::Real {
    max_abs(
        spectrum
            .iter()
            .flat_map(|entry| entry.values.iter().copied()),
    )
}

/// `Σ_c dim(c) · Σ_k term(s_{c,k})` over a compact spectrum, accumulated in
/// `T`: the stored diagonal of each coupled block, whose off-diagonal zeros
/// add nothing to a trace or to any power sum with `p > 0`.
fn spectrum_weighted_sum<D, T, E>(
    spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    weight_of: impl FnMut(SectorId) -> Result<f64, E>,
    term: impl Fn(D) -> T,
) -> Result<T, E>
where
    D: TensorScalar,
    T: Copy + Zero + RecouplingCoefficientAction<f64>,
{
    weighted_sum(
        spectrum
            .iter()
            .map(|entry| (entry.sector, lane_sum(&entry.values, &term))),
        weight_of,
    )
}

/// `dim(c)` through the mode, evaluated in place with a one-entry run cache:
/// a canonical structure lists each coupled sector as one contiguous run of
/// blocks, so this asks once per coupled sector with no allocation and no
/// hashing.
pub(super) fn run_cached_dim<R>(provider: &R) -> impl FnMut(SectorId) -> Result<f64, Error> + '_
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
{
    let mut last: Option<(SectorId, f64)> = None;
    move |sector| match last {
        Some((cached, weight)) if cached == sector => Ok(weight),
        _ => {
            let weight = <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, sector)?;
            last = Some((sector, weight));
            Ok(weight)
        }
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
    S: ReduceExec<R, D>,
{
    /// TensorKit `norm(t)`: the quantum-dimension-weighted Frobenius norm
    /// `sqrt(sum_c dim(c) * sum_ij |self_c[i,j]|^2)`, [`Self::norm_with`] at
    /// `p = 2`, with its storages, costs, rescaling and errors.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let id: TensorMap<_, f64> = TensorMap::isomorphism(engine, &runtime, [&v], [&v])?;
    /// assert!((id.norm(engine)? - 2.0_f64.sqrt()).abs() < 1e-12);
    /// # Ok::<(), symtn::typed::Error>(())
    /// ```
    pub fn norm(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<S::Norm, Error> {
        self.norm_with(cx, 2.0)
    }

    /// TensorKit `norm(t, p)`: the entrywise `p`-norm of the reduced blocks,
    ///
    /// ```text
    /// p == 2       -> sqrt(sum_c dim(c) * sum_ij |self_c[i,j]|^2)
    /// p == Inf     -> max_c max_ij |self_c[i,j]|          (not dim-weighted)
    /// finite p > 0 -> (sum_c dim(c) * sum_ij |self_c[i,j]|^p)^(1/p)
    /// ```
    ///
    /// `p == 2.0` is the quantum-dimension-weighted Frobenius norm and is the
    /// only exponent the CUDA storage supports; `p` is an `f64` exactly as in
    /// TensorKit, so each norm has one spelling. The entrywise norm is never
    /// an operator norm, matrices included.
    ///
    /// For `p == 2`, abelian providers have `dim(c) = 1`, giving the ordinary Frobenius
    /// norm. Compact diagonal input is reduced directly in `O(sum_c k_c)`;
    /// dense input is one pass over the payload. Lazy adjoints read their
    /// parent orientation without materializing. Both admission modes share
    /// this one body; they differ only in how `dim(c)` is asked for.
    ///
    /// On a team engine the Host norm splits its passes across the team as
    /// [`Self::inner`] does, with the same reproducibility.
    ///
    /// The norm has the payload's real dtype, TensorKit's
    /// `real(scalartype(t))`: `f32` for `f32` and `Complex32`, `f64` for
    /// `f64` and `Complex64`, and every storage computes it in that dtype:
    /// the sums, the `dim(c)` weighting and the root. TensorKit's `_norm`
    /// combines blocks in that dtype but may sum a block in `Float64`
    /// (`docs/tensorkit-differences.md`). Unique-fusion
    /// providers reduce the whole payload as one vector (TensorKit's
    /// `norm(t.data, p)`).
    ///
    /// The norm does not overflow or underflow while the norm itself is
    /// representable in that dtype: when the unscaled sum of powers leaves
    /// its range, two more passes rescale every entry by the largest
    /// magnitude, as Julia's `LinearAlgebra.generic_norm2` does. An entry of
    /// NaN magnitude `|x|` gives NaN; otherwise an infinite magnitude gives
    /// `inf`.
    ///
    /// `p == Inf` follows Julia's NaN-propagating `max`: a payload holding
    /// any NaN, including a complex entry whose real or imaginary part alone
    /// is NaN, returns NaN; an infinite entry returns `+inf`; a tensor with no
    /// stored entries returns `+0.0`. Every exponent is one pass over the
    /// payload, `O(sum_c k_c)` on compact diagonal storage.
    ///
    /// # CUDA storage
    ///
    /// The device norm, like the Host norm, sums in the payload's real dtype
    /// within and across coupled sectors and rescues an out-of-range sum the
    /// same way, its rescale dividing by the largest component magnitude. A
    /// call makes one launch and one download, whatever the sector count,
    /// and one more of each only when the sum left the range (the maximum
    /// comes with the first pass); the engine
    /// keeps the block table, so only its first call on a block structure
    /// also uploads one.
    ///
    /// On tracked storage (feature `autodiff`) the `p = 2` norm is recorded
    /// and returned as an `AdScalar` of the same real dtype; its gradient at
    /// a zero tensor is zero (TensorKit divides by `hypot(norm, eps)`).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidArgument`] when `p` is NaN, zero, negative, or
    ///   `-inf`; TensorKit throws `ArgumentError` over the same domain.
    /// - `Error::UnsupportedAutodiff` for any other `p` on tracked
    ///   storage: TensorKit's derivative rule is for `p = 2` only.
    /// - [`Error::UnsupportedOnDevice`] for any other `p != 2` on CUDA
    ///   storage, rather than a hidden Host transfer.
    /// - If a checked provider cannot supply a quantum dimension, its original
    ///   error is available as the source. An invalid coupled-sector layout
    ///   returns [`Error::Core`].
    /// - A multiplicity-free provider whose `Complex64` quantum dimension has
    ///   a nonzero imaginary part (no unitary category has one) is refused
    ///   with [`Error::Operation`] wrapping
    ///   [`OperationError::InvalidArgument`].
    ///   Unique-fusion providers never read the dimension here, as TensorKit's
    ///   `norm` and `inner` do not.
    ///   [`Self::inner`] and [`Self::tr`] report the same refusal (`tr` also
    ///   for Unique fusion).
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let id: TensorMap<_, f64> = TensorMap::isomorphism(engine, &runtime, [&v], [&v])?;
    /// let twice = id.axpby(engine, 1.0, &id, 1.0)?;
    /// assert!((twice.norm_with(engine, 2.0)? - 2.0_f64.sqrt() * 2.0).abs() < 1e-12);
    /// assert_eq!(twice.norm_with(engine, f64::INFINITY)?, 2.0);
    /// assert_eq!(id.inner(engine, &id)?, 2.0);
    /// assert_eq!(id.tr(engine)?, 2.0);
    /// # Ok::<(), symtn::typed::Error>(())
    /// ```
    pub fn norm_with(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        p: f64,
    ) -> Result<S::Norm, Error> {
        let engines = &mut cx.engines();
        self.norm_impl(engines, p)
    }

    fn norm_impl(&self, engines: &mut Engines<'_>, p: f64) -> Result<S::Norm, Error> {
        // Checked before any dispatch so an invalid `p` is rejected the same
        // way on every representation and storage.
        validate_norm_p(p)?;
        if let Some(spectrum) = S::as_host(EXEC, self).and_then(TensorMap::spectrum) {
            admit_host_engine(engines)?;
            let norm = compact_norm(spectrum, self.logical_space().provider(), p)?;
            return S::host_norm(EXEC, norm);
        }
        // Every entrywise norm is adjoint invariant: reduce the parent's
        // payload without materializing the logical adjoint.
        if let TypedTensorRepr::Adjoint(view) = &self.repr {
            return S::dense_norm(
                engines,
                EXEC,
                &Self {
                    runtime: self.runtime.clone(),
                    repr: TypedTensorRepr::Owned(Arc::clone(&view.parent)),
                },
                p,
            );
        }
        S::dense_norm(engines, EXEC, self, p)
    }

    /// Returns the quantum-dimension-weighted Frobenius inner product
    /// `sum_c dim(c) * sum_ij conj(self_c[i,j]) * other_c[i,j]`.
    ///
    /// The product is conjugate-linear in `self`, and `self.inner(&self)` is
    /// `self.norm()^2` up to floating-point error. Both tensors must share the
    /// same runtime, hom space, and block layout. A compact
    /// diagonal operand is reduced directly from its stored spectrum in
    /// `O(sum_c k_c)` payload reads, including against a dense lazy adjoint;
    /// it is never densified. Its off-diagonal entries are structural zeros,
    /// so matching dense off-diagonal values are not read even when they are
    /// `NaN` or infinite. This deliberately differs from TensorKit 0.17's
    /// current generic mixed-block reduction, which visits those stored dense
    /// positions and therefore propagates their non-finite values. See
    /// [`Self::norm`] for the weighting, lazy behavior, and example.
    ///
    /// Every storage sums and weights in the payload type `D`, as TensorKit
    /// does, so an `f32` product has `f32` rounding and is infinite when the
    /// sum passes `f32::MAX`, also where [`Self::norm`], which rescales, is
    /// finite. On Host storage the sum inside one block is itself blocked, so
    /// its rounding error does not grow in proportion to the block's length.
    /// The partial sums are then added one by one, as TensorKit adds its
    /// sector partials, which adds up to (number of partials) · `u` to the
    /// relative error bound, `u` the unit roundoff of `D`'s real dtype. There
    /// is one partial per coupled sector, one per fusion-tree block for a
    /// lazy adjoint operand, and a single one for a dense unique-fusion
    /// payload; a team adds one per chunk. On a
    /// team engine whose dispatch cost the payload pays for, the sum is split
    /// into fixed chunks of the flat payload across the engine's team and
    /// the chunk partials are added in chunk order: the result is bitwise
    /// reproducible for fixed inputs, engine width and build, and may differ
    /// in rounding from a call on another width. If an intermediate partial
    /// sum overflows, the result is unspecified among ±Inf/NaN.
    ///
    /// On CUDA storage one block-dot launch sums every coupled sector in `D`
    /// in a fixed order, so a replay is bitwise reproducible, though not
    /// bitwise the Host's value; no operand is copied. A
    /// call makes one launch and one download, whatever the sector count,
    /// plus one table upload on the engine's first call with a block
    /// structure. A lazy adjoint CUDA operand returns
    /// [`Error::UnsupportedOnDevice`].
    ///
    /// On tracked storage (feature `autodiff`) the product is recorded and
    /// returned as an `AdScalar<D>`: a product of `D` tensors is a `D`,
    /// complex for complex tensors even when `self == other`.
    #[doc(alias = "dot")]
    pub fn inner(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &TensorMap<R, D, S>,
    ) -> Result<S::Inner, Error> {
        let engines = &mut cx.engines();
        self.inner_impl(engines, other)
    }

    fn inner_impl(
        &self,
        engines: &mut Engines<'_>,
        other: &TensorMap<R, D, S>,
    ) -> Result<S::Inner, Error> {
        super::linear_ops::require_same_runtime_and_space(self, other)?;
        if let (Some(lhs), Some(rhs)) = (S::as_host(EXEC, self), S::as_host(EXEC, other)) {
            if lhs.spectrum().is_some() || rhs.spectrum().is_some() {
                admit_host_engine(engines)?;
            }
            if let Some(value) = lhs.compact_inner_arms(rhs)? {
                return S::host_inner(EXEC, value);
            }
        }
        S::dense_inner(engines, EXEC, self, other)
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R> + TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ReduceExec<R, D> + ElementwiseExec<R, D>,
    S::Norm: ScaleByInverse<R, D, S>,
{
    /// TensorKit `normalize(t)`: `self` scaled by `1 / norm(self)`,
    /// composed from [`Self::norm`] and [`Self::scale`], so it has their
    /// storages, representations and costs. The result has unit 2-norm up
    /// to rounding; another `p` is `scale` by `1 / norm_with(p)`. The
    /// reciprocal is taken in the norm's real dtype, as TensorKit's
    /// `inv(norm(t))`.
    ///
    /// On tracked storage (feature `autodiff`) it is the tracked `scale` by
    /// the reciprocal of the tracked norm, so it differentiates through the
    /// norm.
    ///
    /// # Errors
    ///
    /// [`Self::norm`]'s errors, and [`Error::InvalidArgument`] when the norm
    /// is zero. TensorKit scales by `inv(0) = Inf` there and returns NaN
    /// entries; symtn refuses instead, as [`Self::inv`] refuses a zero
    /// divisor. A NaN or infinite norm is not refused: its reciprocal scales
    /// as in TensorKit.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{Error, GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let id: TensorMap<_, f64> = TensorMap::isomorphism(engine, &runtime, [&v], [&v])?;
    /// let unit = id.normalize(engine)?;
    /// assert!((unit.norm(engine)? - 1.0).abs() < 1e-12);
    /// let zero = id.scale(engine, 0.0)?;
    /// assert!(matches!(zero.normalize(engine), Err(Error::InvalidArgument(_))));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn normalize(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        let norm = self.norm_impl(engines, 2.0)?;
        norm.scale_by_inverse(engines, EXEC, self)
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R> + TypedAdjointSpace<R>,
    D: TensorScalar,
{
    /// TensorKit `normalize!(t)`: [`Self::normalize`] in place, through
    /// [`Self::scale_in_place`], so nothing is allocated.
    ///
    /// # Errors
    ///
    /// As [`Self::normalize`], checked before the receiver is written, then
    /// [`Self::scale_in_place`]'s [`Error::DestinationShared`]; an error
    /// leaves the receiver unchanged.
    pub fn normalize_in_place(
        &mut self,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<(), Error> {
        let engines = &mut cx.engines();
        let factor = inverse_norm(self.norm_impl(engines, 2.0)?)?;
        self.scale_in_place(engines, D::from_real(factor.into()))
    }
}

/// `1 / norm` in the norm's own dtype, refused for a zero norm (see
/// [`TensorMap::normalize`]).
///
/// Why the `f64` detour is not a widened reciprocal: `f64` carries more than
/// twice `f32`'s significand, so rounding the `f64` quotient of an `f32` norm
/// gives exactly the correctly rounded `f32` reciprocal.
pub(super) fn inverse_norm<F: FactorScalar + Into<f64>>(norm: F) -> Result<F, Error> {
    let norm: f64 = norm.into();
    if norm == 0.0 {
        return Err(Error::InvalidArgument(
            "normalize of a tensor whose norm is zero".into(),
        ));
    }
    Ok(F::from_real(norm.recip()))
}

/// What [`TensorMap::norm`] returns on a storage, as the factor
/// [`TensorMap::normalize`] divides by: a real scalar of the payload's
/// precision scales through [`TensorMap::scale`], a tracked scalar through
/// the tracked scale by a scalar.
#[doc(hidden)]
pub trait ScaleByInverse<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    /// `t / self`.
    fn scale_by_inverse(
        self,
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, S>,
    ) -> Result<TensorMap<R, D, S>, Error>;
}

impl<R, D, S, F> ScaleByInverse<R, D, S> for F
where
    R: TypedSectorAdmission,
    R::Mode: TypedAdjointSpace<R>,
    D: TensorScalar + FactorScalar<Real = F>,
    F: FactorScalar + Into<f64>,
    S: ElementwiseExec<R, D>,
{
    fn scale_by_inverse(
        self,
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, S>,
    ) -> Result<TensorMap<R, D, S>, Error> {
        let factor = inverse_norm(self)?;
        t.scale(engines, D::from_real(factor.into()))
    }
}

/// The compact arm of [`TensorMap::norm_with`] over a validated `p`: the stored
/// diagonal of each coupled block, in `O(sum_c k_c)`.
fn compact_norm<R, D>(
    spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    provider: &R,
    p: f64,
) -> Result<<D as FactorScalar>::Real, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    if p.is_infinite() {
        return Ok(spectrum_max_abs(spectrum));
    }
    let sum = if p == 2.0 {
        spectrum_weighted_sum(spectrum, run_cached_dim(provider), |value: D| {
            value.abs2_real()
        })?
    } else {
        let p_real = <D as FactorScalar>::Real::from_real(p);
        spectrum_weighted_sum(spectrum, run_cached_dim(provider), |value: D| {
            value.abs_real().powf(p_real)
        })?
    };
    rescaled_power_norm(
        sum,
        p,
        || spectrum_max_abs(spectrum),
        |max| {
            spectrum_weighted_sum(spectrum, run_cached_dim(provider), |value| {
                scaled_power(value, max, p)
            })
        },
    )
}

/// The dense kernels of `norm` and `inner` for one storage.
///
/// [`TensorMap::norm`] and [`TensorMap::inner`] own admission, the compact
/// arms and the lazy-adjoint redirect of `norm`; each calls exactly one of
/// these kernels last. A storage without a kernel for an argument returns
/// [`Error::UnsupportedOnDevice`] there.
#[doc(hidden)]
pub trait ReduceExec<R, D>: TypedStorage<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
{
    /// What [`TensorMap::norm`] returns: the payload's real dtype
    /// `D::Real`, or a recorded scalar of it on tracked storage.
    type Norm;
    /// What [`TensorMap::inner`] returns: `D`, or a recorded scalar on
    /// tracked storage.
    type Inner;

    /// A compact arm's norm as [`Self::Norm`]. Reached only after `as_host`
    /// returned `Some`, so a storage without Host tensors never builds one.
    fn host_norm(_: ExecToken, value: <D as FactorScalar>::Real) -> Result<Self::Norm, Error>
    where
        D: FactorScalar;

    /// A compact arm's inner product as [`Self::Inner`], as
    /// [`Self::host_norm`].
    fn host_inner(_: ExecToken, value: D) -> Result<Self::Inner, Error>;

    /// `norm(t, p)` of an owned dense tensor, `p` already validated.
    fn dense_norm(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        p: f64,
    ) -> Result<Self::Norm, Error>;

    /// `inner(x, y)` of two dense operands, owned or lazy adjoint, on one
    /// runtime and one space.
    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<Self::Inner, Error>;
}

impl<R, D> ReduceExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    type Norm = <D as FactorScalar>::Real;
    type Inner = D;

    fn host_norm(
        _: ExecToken,
        value: <D as FactorScalar>::Real,
    ) -> Result<<D as FactorScalar>::Real, Error> {
        Ok(value)
    }

    fn host_inner(_: ExecToken, value: D) -> Result<D, Error> {
        Ok(value)
    }

    fn dense_norm(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        p: f64,
    ) -> Result<<D as FactorScalar>::Real, Error> {
        admit_host_engine(engines)?;
        let provider = t.logical_space().provider();
        let payload = t
            .owned_body()
            .expect("owned norm input")
            .materialized_dense_data();
        let unique = <R::Mode as TypedTensorModeDispatch<R>>::fusion_style(EXEC, provider)
            == symtn_core::FusionStyleKind::Unique;
        host_dense_norm(
            crate::typed::host_engine(engines),
            unique,
            t.logical_space().space().structure(),
            t.logical_space().space().nout(),
            &payload,
            run_cached_dim(provider),
            p,
        )
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D>,
        y: &TensorMap<R, D>,
    ) -> Result<D, Error> {
        admit_host_engine(engines)?;
        let provider = x.logical_space().provider();
        if matches!(&x.repr, TypedTensorRepr::Adjoint(_))
            || matches!(&y.repr, TypedTensorRepr::Adjoint(_))
        {
            let (lhs_operand, lhs_data) = x.fusion_operand_and_data();
            let (rhs_operand, rhs_data) = y.fusion_operand_and_data();
            return match (&x.repr, &y.repr) {
                (TypedTensorRepr::Adjoint(lhs), TypedTensorRepr::Adjoint(rhs)) => {
                    symtn_tensors::oriented_fusion_inner_with(
                        lhs.parent.space.space().structure(),
                        symtn_tensors::FusionOperand::direct(rhs.parent.space.space()),
                        rhs.parent_data(),
                        symtn_tensors::FusionOperand::direct(lhs.parent.space.space()),
                        lhs.parent_data(),
                        run_cached_dim(provider),
                    )
                }
                _ => symtn_tensors::oriented_fusion_inner_with(
                    x.logical_space().space().structure(),
                    lhs_operand,
                    &lhs_data,
                    rhs_operand,
                    &rhs_data,
                    run_cached_dim(provider),
                ),
            };
        }
        let unique = <R::Mode as TypedTensorModeDispatch<R>>::fusion_style(EXEC, provider)
            == symtn_core::FusionStyleKind::Unique;
        let lhs = x
            .owned_body()
            .expect("owned inner input")
            .materialized_dense_data();
        let rhs = y
            .owned_body()
            .expect("owned inner input")
            .materialized_dense_data();
        host_weighted_inner(
            crate::typed::host_engine(engines),
            unique,
            x.logical_space().space().structure(),
            x.logical_space().space().nout(),
            &lhs,
            &rhs,
            run_cached_dim(provider),
        )
    }
}

/// The owned dense Host kernel of `inner`, shared by [`ReduceExec::dense_inner`]
/// and the tracked `inner` executor: [`weighted_payload_sum`] of the
/// conjugated products in `D`, on the engine's team when the payload pays for
/// it.
pub(super) fn host_weighted_inner<D, E>(
    engine: &mut dyn Engine,
    unique: bool,
    structure: &BlockStructure,
    nout: usize,
    lhs: &[D],
    rhs: &[D],
    weight_of: impl FnMut(SectorId) -> Result<f64, E>,
) -> Result<D, E>
where
    D: TensorScalar,
    E: From<Error>,
{
    if lhs.len() != rhs.len() {
        return Err(internal_layout_error("inner operands of different payload lengths").into());
    }
    vector_region(engine, lhs.len(), |exec| {
        weighted_payload_sum(
            unique,
            structure,
            nout,
            lhs.len(),
            weight_of,
            exec,
            |piece| conj_dot(&lhs[piece.clone()], &rhs[piece]),
        )
    })
    .map_err(Error::from)?
}

/// The owned dense Host kernel of `norm(t, p)`, `p` validated, shared by
/// [`ReduceExec::dense_norm`] and the tracked `norm` executor: every pass in
/// the payload's real dtype.
pub(super) fn host_dense_norm<D, E>(
    engine: &mut dyn Engine,
    unique: bool,
    structure: &BlockStructure,
    nout: usize,
    data: &[D],
    weight_of: impl FnMut(SectorId) -> Result<f64, E>,
    p: f64,
) -> Result<<D as FactorScalar>::Real, E>
where
    D: TensorScalar,
    E: From<Error>,
{
    // Every pass asks `weight_of` on the calling thread, one after another.
    let weight_of = std::cell::RefCell::new(weight_of);
    let weight = |sector| (weight_of.borrow_mut())(sector);
    // One token for every pass: the sum and, out of range, the rescue's
    // maximum and scaled sum.
    vector_region(engine, data.len(), |exec| {
        let exec = std::cell::RefCell::new(exec);
        let max = || -> Result<<D as FactorScalar>::Real, Error> {
            let mut exec = exec.borrow_mut();
            if exec.is_serial() {
                Ok(max_abs(data.iter().copied()))
            } else {
                super::numeric::chunked_max_abs(data, exec.reborrow())
            }
        };
        if p.is_infinite() {
            return Ok(max()?);
        }
        let sum_of = |partial: &(dyn Fn(Range<usize>) -> <D as FactorScalar>::Real + Sync)| {
            weighted_payload_sum(
                unique,
                structure,
                nout,
                data.len(),
                weight,
                exec.borrow_mut().reborrow(),
                partial,
            )
        };
        let sum = if p == 2.0 {
            sum_of(&|piece| lane_sum(&data[piece], |value| value.abs2_real()))?
        } else {
            let p_real = <D as FactorScalar>::Real::from_real(p);
            sum_of(&|piece| lane_sum(&data[piece], |value| value.abs_real().powf(p_real)))?
        };
        // `rescaled_power_norm` takes an infallible scale; a failed
        // maximum returns NaN there (which ends the rescue) and is
        // reported here.
        let mut failed = None;
        let norm = rescaled_power_norm(
            sum,
            p,
            || {
                max().unwrap_or_else(|error| {
                    failed = Some(error);
                    <D as FactorScalar>::Real::nan()
                })
            },
            |max| sum_of(&|piece| lane_sum(&data[piece], |value| scaled_power(value, max, p))),
        )?;
        match failed {
            Some(error) => Err(error.into()),
            None => Ok(norm),
        }
    })
    .map_err(Error::from)?
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    /// The compact arms of [`Self::inner`]: `None` when neither operand is
    /// compact. Compact operands reduce without materializing their
    /// structural zeros.
    fn compact_inner_arms(&self, other: &Self) -> Result<Option<D>, Error> {
        match (self.spectrum(), other.spectrum()) {
            (Some(lhs), Some(rhs)) => {
                compact_inner(lhs, rhs, run_cached_dim(self.logical_space().provider()))
            }
            (Some(lhs), None) => Self::compact_dense_inner(lhs, other, true),
            (None, Some(rhs)) => Self::compact_dense_inner(rhs, self, false),
            (None, None) => return Ok(None),
        }
        .map(Some)
    }

    /// Mixed compact/dense inner over the stored diagonal only. A compact
    /// operand defines structural zeros off diagonal, so those dense entries
    /// are not part of this reduction (including non-finite values).
    fn compact_dense_inner(
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
        dense: &Self,
        compact_is_lhs: bool,
    ) -> Result<D, Error> {
        let logical_structure = dense.logical_space().space().structure();
        let (data_structure, data, dense_is_adjoint) = match &dense.repr {
            TypedTensorRepr::Owned(body) => {
                let TypedData::Dense(data) = body.data.as_ref() else {
                    unreachable!("mixed compact/dense dispatch requires a dense operand")
                };
                (body.space.space().structure(), data.as_slice(), false)
            }
            TypedTensorRepr::Adjoint(view) => (
                view.parent.space.space().structure(),
                view.parent_data(),
                true,
            ),
        };
        if logical_structure.block_count() != spectrum.len()
            || data_structure.required_len() != data.len()
        {
            return Err(spectra_disagree());
        }
        // A compact operand proves a rank-(1,1) bond endomorphism. Its equal
        // codomain and domain make the adjoint parent's admitted structure
        // content-identical to the logical structure, including block order.
        // Compare that contract once in O(G), then traverse both in lockstep;
        // per-block indexed lookup would make this O(G log G).
        if dense_is_adjoint && logical_structure != data_structure {
            return Err(internal_layout_error(
                "compact/dense inner adjoint parent has a different bond layout",
            ));
        }

        let provider = dense.logical_space().provider();
        let mut total = D::zero();
        for (index, entry) in spectrum.iter().enumerate() {
            let logical_block = logical_structure.block(index).map_err(Error::from)?;
            let Some(pair) = logical_block.key().as_fusion_tree_pair() else {
                return Err(spectra_disagree());
            };
            if pair.codomain_tree().coupled() != entry.sector
                || logical_block.shape().len() != 2
                || logical_block.shape()[0] != logical_block.shape()[1]
                || logical_block.shape()[0] != entry.values.len()
            {
                return Err(spectra_disagree());
            }
            let data_block = data_structure.block(index).map_err(Error::from)?;
            if data_block.shape().len() != 2
                || data_block.shape()[0] != data_block.shape()[1]
                || data_block.shape()[0] != entry.values.len()
            {
                return Err(spectra_disagree());
            }
            let stride = data_block.strides()[0] + data_block.strides()[1];
            let offset = data_block.offset();
            if (entry.values.len().checked_sub(1))
                .is_some_and(|last| offset + last * stride >= data.len())
            {
                return Err(internal_layout_error(
                    "compact/dense inner diagonal exceeds scalar storage",
                ));
            }
            let partial = strided_sum(entry.values.len(), |i| {
                let (compact_value, dense_value) = (entry.values[i], data[offset + i * stride]);
                match (compact_is_lhs, dense_is_adjoint) {
                    (true, false) => FactorScalar::adjoint(compact_value) * dense_value,
                    (true, true) => {
                        FactorScalar::adjoint(compact_value) * FactorScalar::adjoint(dense_value)
                    }
                    (false, false) => FactorScalar::adjoint(dense_value) * compact_value,
                    (false, true) => dense_value * compact_value,
                }
            });
            let weight = <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, entry.sector)?;
            total = total + partial.scale_by_coefficient(weight);
        }
        Ok(total)
    }

    /// The parent of a lazy adjoint, as an owned tensor.
    fn adjoint_parent(view: &Arc<TypedAdjointView<R, D>>, runtime: &Runtime) -> Self {
        Self {
            runtime: runtime.clone(),
            repr: TypedTensorRepr::Owned(Arc::clone(&view.parent)),
        }
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
    S: ScalarExec<R, D>,
{
    /// Returns the quantum-dimension-weighted block trace
    /// `sum_c dim(c) * Tr(self_c)` of an endomorphism.
    ///
    /// The codomain and domain legs must be exactly equal. This is TensorKit's
    /// `tr`; it is not a positivity claim, and the result may be negative or
    /// complex. It also is not the fermionic supertrace: no twist factor is
    /// applied. Use [`Self::trace_pairs`] for the categorical contraction
    /// trace, which includes the provider's pivotal/twist data.
    ///
    /// The sum and the weighting run in the payload type `D`, with the
    /// rounding of [`Self::inner`]; the partials added one by one are the
    /// diagonals of the coupled fusion trees. Compact diagonal input is summed directly in
    /// `O(sum_c k_c)`. A
    /// lazy adjoint returns the conjugate of its parent's trace without
    /// materializing. On tracked storage (feature `autodiff`) the trace is
    /// recorded and returned as an `AdScalar<D>`: a sum of `D` entries is a
    /// `D`, complex for complex tensors even for a Hermitian one. See [`Self::norm`] for a
    /// runnable example.
    ///
    /// The weight is the real quantum dimension also for a rule with
    /// complex categorical coefficients (TensorKit's real `dimscalartype`):
    ///
    /// ```
    /// use symtn::sector::{
    ///     CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, SectorCodec, SectorId,
    ///     TableCategory,
    /// };
    /// use symtn::typed::{Complex64, GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let category = TableCategory::fibonacci();
    /// let rule = CategoryRule::try_new(
    ///     category,
    ///     EnumeratedCodec::<MultiplicityFreeAdmissionMode>::new(),
    /// )
    /// .unwrap();
    /// let tau_label = rule.decode_sector(SectorId::new(1)).unwrap();
    /// let tau = GradedSpace::new(
    ///     rule,
    ///     [(tau_label, 1)],
    /// )?;
    /// let id: TensorMap<_, Complex64> =
    ///     TensorMap::isomorphism(engine, &runtime, [&tau], [&tau])?;
    /// let golden_ratio = (1.0 + 5.0_f64.sqrt()) / 2.0;
    /// assert!((id.tr(engine)? - Complex64::new(golden_ratio, 0.0)).norm() < 1e-15);
    /// # Ok::<(), symtn::typed::Error>(())
    /// ```
    pub fn tr(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<S::Inner, Error> {
        let engines = &mut cx.engines();
        self.tr_impl(engines)
    }

    fn tr_impl(&self, engines: &mut Engines<'_>) -> Result<S::Inner, Error> {
        admit_host_engine(engines)?;
        let hom = self.logical_space().space().homspace();
        // The weighted trace below indexes codomain axis `i` together with
        // domain axis `nout + i` and would be meaningless without this check.
        if hom.codomain().legs() != hom.domain().legs() {
            return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
                message: "tr() requires an endomorphism (domain == codomain)",
            }));
        }
        if let Some(host) = S::as_host(EXEC, self) {
            if let Some(spectrum) = host.spectrum() {
                // `Σ_c dim(c) * Σ_i d_i`: TensorKit's block trace on a
                // `DiagonalTensorMap`, read straight off the stored values.
                let weight_of = run_cached_dim(self.logical_space().provider());
                let trace = spectrum_weighted_sum(spectrum, weight_of, |value| value)?;
                return S::host_inner(EXEC, trace);
            }
            if let TypedTensorRepr::Adjoint(view) = &host.repr {
                let parent = TensorMap::adjoint_parent(view, &host.runtime).tr(&mut *engines)?;
                return S::host_inner(EXEC, FactorScalar::adjoint(parent));
            }
        }
        S::dense_tr(engines, EXEC, self)
    }
}

/// The dense kernels of `tr` and `scalar` for one storage: Host and tracked
/// storage have them, device storage does not.
///
/// [`TensorMap::tr`] and [`TensorMap::scalar`] own admission and the Host
/// compact and lazy-adjoint arms; each calls exactly one of these kernels
/// last.
#[doc(hidden)]
pub trait ScalarExec<R, D>: ReduceExec<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
{
    /// `tr(t)` of an owned dense endomorphism.
    fn dense_tr(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Self::Inner, Error>;

    /// `scalar(t)` of a rank-0 tensor, owned or lazy adjoint.
    fn dense_scalar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Self::Inner, Error>;
}

impl<R, D> ScalarExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    fn dense_tr(_: &mut Engines<'_>, _: ExecToken, t: &TensorMap<R, D>) -> Result<D, Error> {
        weighted_trace(
            t.logical_space().space().structure(),
            t.logical_space().space().nout(),
            t.owned_body()
                .expect("owned trace input")
                .materialized_dense_data()
                .as_ref(),
            run_cached_dim(t.logical_space().provider()),
        )
    }

    fn dense_scalar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
    ) -> Result<D, Error> {
        Ok(rank0_value(
            t.materialized_body_uncached(engines)?
                .materialized_dense_data()
                .as_ref(),
        ))
    }
}
