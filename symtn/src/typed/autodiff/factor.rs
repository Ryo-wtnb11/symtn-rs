//! The tracked factorizations: one extension op whose executor runs the
//! untracked decomposition, and its derivative rules. Each factorization
//! supplies a [`PayloadFactor`]; the op, its executor, the rule and the
//! degeneracy policy are shared. Every family emits MatrixAlgebraKit's
//! pushforward as tracked ops, and every family but `svd_compact` its
//! pullback too, so their derivatives differentiate again. The pullback of
//! `svd_compact` is one fused op that applies MatrixAlgebraKit's pullback to
//! every coupled sector, first order only.

use num_complex::Complex64;

use super::*;

pub(super) const FACTOR_FAMILY: &str = "symtn.factorization.v1";
pub(super) const FACTOR_PULLBACK_FAMILY: &str = "symtn.factorization_pullback.v1";

impl<R, D> FactorExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn with_factor_view<T>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&TensorMap<R, D, Self>, &mut Engines<'_>) -> Result<T, FacadeError<R>>,
    ) -> Result<T, FacadeError<R>>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        t.with_leg_roles(engines, rows, cols, op)
    }

    fn qr_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Qr<TensorMap<R, D, Self>>, FacadeError<R>> {
        let [q, r] = super::qr::record_qr(engines, t, false)?;
        Ok(Qr { q, r })
    }

    fn svd_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Svd<TensorMap<R, D, Self>>, FacadeError<R>> {
        super::svd::record_svd(engines, t)
    }

    fn svd_trunc(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<crate::typed::factorize::TruncatedSvd<R, D, Self>, FacadeError<R>>
    where
        D: FactorizationScalar + SpectrumMagnitude,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let factors = super::svd::record_svd(engines, t)?;
            // The kept set is discrete: it is decided on the detached spectrum.
            let spectra = untracked(&factors.s, payload(&factors.s)?)?.diagview(&mut *engines)?;
            crate::typed::factorize::truncate_svd(engines, factors, &spectra, truncation)
        })
    }

    fn eigh_full(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D, Self>>, FacadeError<R>> {
        super::eigh::record_eigh(engines, t, hermitian_tol)
    }

    fn eigh_full_stack(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &EighFullPlan<R, D, Self>,
        _: &StackedTensorMap<R, D, Self>,
        _: &mut Option<super::super::batched::StackPair<R, D, Self>>,
        _: &mut EighFullWorkspace<R, D, Self>,
    ) -> Result<(), BatchError>
    where
        R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    {
        Err(unsupported("EighFullPlan").into())
    }
}

impl<R, D> LqExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn lq_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<TensorMap<R, D, Self>>, FacadeError<R>> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let [l, q] = super::qr::record_qr(engines, t, true)?;
            Ok(Lq { l, q })
        })
    }
}

/// The tolerances of the session `engines` came from, which a tracked
/// factorization records with its op.
pub(super) fn session_tol(engines: &mut Engines<'_>) -> Result<FactorizationAdTol, Error> {
    let state = engines.ad_state().ok_or_else(outside_session)?;
    state.factorization_tol.ok_or_else(|| {
        Error::InvalidArgument(
            "a tracked factorization needs AdSession::set_factorization_tol first".into(),
        )
    })
}

/// `t`'s payload, read by `check`: the untracked call's input checks.
pub(super) fn check_payload<R, D: TensorScalar>(
    t: &TensorMap<R, D, Tracked>,
    check: impl FnOnce(&[D]) -> Result<(), Error>,
) -> Result<(), Error> {
    let value = payload(t)?;
    let guard = value.value().map_err(ad_error)?;
    check(guard.as_slice::<D>().map_err(ad_error)?)
}

/// Records the factorization `kind` of `t`'s payload onto the staged
/// `outputs`, under the session's tolerances `tol`, and publishes each
/// output on its space.
pub(super) fn record_factor<R, D, K, const N: usize>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    outputs: [BoundDynamicFusionMapSpace<R>; N],
    kind: K,
    tol: FactorizationAdTol,
) -> Result<[TensorMap<R, D, Tracked>; N], Error>
where
    FactorMap<R, D, K>: PayloadFactor + 'static,
{
    let map = FactorMap {
        runtime: t.runtime.clone(),
        source: t.logical_space().clone(),
        outputs: outputs.to_vec(),
        kind,
        dtype: std::marker::PhantomData,
    };
    let op = FactorOp {
        map: Arc::new(map),
        tol,
    };
    let values = record_all(engines, Arc::new(op), &[payload(t)?])?;
    let published: Vec<_> = outputs
        .into_iter()
        .zip(values)
        .map(|(space, value)| t.published(space, Tracked { value }))
        .collect();
    published
        .try_into()
        .map_err(|_| Error::Internal("a tracked factorization returns each of its factors"))
}

/// The tracked factorizations, as errors and cautions name them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FactorOperation {
    EighFull = 0,
    SvdCompact = 1,
    QrCompact = 2,
    LqCompact = 3,
}

impl FactorOperation {
    /// The name, and the name [`Error::UnsupportedAutodiff`] gives its
    /// second order through a fused pullback.
    fn names(self) -> [&'static str; 2] {
        macro_rules! names {
            ($name:literal) => {
                [$name, concat!($name, " at second order")]
            };
        }
        match self {
            Self::EighFull => names!("eigh_full"),
            Self::SvdCompact => names!("svd_compact"),
            Self::QrCompact => names!("qr_compact"),
            Self::LqCompact => names!("lq_compact"),
        }
    }

    pub(super) fn name(self) -> &'static str {
        self.names()[0]
    }

    fn second_order(self) -> &'static str {
        self.names()[1]
    }
}

/// What [`FactorOp`] and [`FactorPullbackOp`] need of a factorization's
/// rule-typed map.
pub(super) trait PayloadFactor: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn operation(&self) -> FactorOperation;

    /// The payload lengths of the outputs, in order.
    fn output_lens(&self) -> Vec<usize>;

    /// The payload length of the source.
    fn source_len(&self) -> usize;

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn PayloadFactor) -> bool;

    /// The untracked factorization of `input`, one tensor per output.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;

    /// The tangent of every output (absent where `active` is false or the
    /// source's `tangent` is) from the source's `tangent`, emitted as
    /// tracked ops.
    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError>;

    /// The source's cotangent from the output cotangents (at least one
    /// present), emitted as tracked ops; `None` for `svd_compact`, which
    /// pulls back through [`FactorPullbackOp`].
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Option<Result<ProgramValue, SemanticAdError>>;

    /// MatrixAlgebraKit's pullback from every output and the output
    /// cotangents (`None` where absent). A refused cotangent
    /// ([`Error::GaugeDependentCotangent`]) and every [`Caution`] go to
    /// `log`, the running session's.
    fn pullback(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;
}

/// A factorization of a payload on `source` into payloads on `outputs`,
/// what every family shares; `kind` is the family's own part.
pub(super) struct FactorMap<R, D, K> {
    pub(super) runtime: Runtime,
    pub(super) source: BoundDynamicFusionMapSpace<R>,
    /// The staged space of each output, in output order.
    pub(super) outputs: Vec<BoundDynamicFusionMapSpace<R>>,
    pub(super) kind: K,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D, K> std::fmt::Debug for FactorMap<R, D, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FactorMap").finish_non_exhaustive()
    }
}

impl<R, D: TensorScalar, K> FactorMap<R, D, K> {
    /// The Host tensor on `space` holding a copy of `input`.
    pub(super) fn host(
        &self,
        space: &BoundDynamicFusionMapSpace<R>,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<TensorMap<R, D>> {
        Ok(host(&self.runtime, space, input.as_slice::<D>()?.to_vec()))
    }
}

/// A factorization family's own part of a [`FactorMap`].
pub(super) trait FactorKind<R: TypedSectorAdmission, D>:
    Sized + Send + Sync + 'static
where
    R::Mode: TypedTensorModeDispatch<R>,
{
    fn operation(&self) -> FactorOperation;

    /// Equality of the family's own fields.
    fn same(&self, other: &Self) -> bool;

    /// The untracked factorization of `t` on its current split, one tensor
    /// per output.
    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>>;

    /// [`PayloadFactor::linearize`] of `map`.
    fn linearize(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError>;

    /// [`PayloadFactor::vjp`] of `map`.
    fn vjp(
        &self,
        _: &FactorMap<R, D, Self>,
        _: &mut SemanticProgramBuilder,
        _: &[ProgramValue],
        _: &[AdValue],
        _: FactorizationAdTol,
    ) -> Option<Result<ProgramValue, SemanticAdError>> {
        None
    }

    /// [`PayloadFactor::pullback`] of `map`; a family with a composed
    /// [`Self::vjp`] never records the fused pullback op and has none.
    fn pullback(
        &self,
        _: &FactorMap<R, D, Self>,
        _: &mut Engines<'_>,
        _: &[TensorRead<'_>],
        _: &[Option<&TensorRead<'_>>],
        _: FactorizationAdTol,
        _: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        Err(failure(FACTOR_PULLBACK_FAMILY)(
            &"a factorization with composed rules has no fused pullback",
        ))
    }
}

/// The legs of a tensor's current split: `(codomain, domain)` axes.
pub(super) fn current_split<R, D>(t: &TensorMap<R, D>) -> (Vec<usize>, Vec<usize>) {
    let (nout, rank) = (t.codomain_rank(), t.rank());
    ((0..nout).collect(), (nout..rank).collect())
}

impl<R, D, K> PayloadFactor for FactorMap<R, D, K>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorModeDispatch<R>,
    D: TensorScalar,
    K: FactorKind<R, D>,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn operation(&self) -> FactorOperation {
        self.kind.operation()
    }

    fn output_lens(&self) -> Vec<usize> {
        self.outputs
            .iter()
            .map(|space| space.space().required_len())
            .collect()
    }

    fn source_len(&self) -> usize {
        self.source.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(self.operation() as u8);
        for len in self.output_lens() {
            hasher.write_usize(len);
        }
        hasher.write_usize(self.source_len());
        hasher.write_usize(self.source.space().nout());
    }

    fn same(&self, other: &dyn PayloadFactor) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.kind.same(&other.kind)
                && self.source.space() == other.source.space()
                && self.outputs.len() == other.outputs.len()
                && self
                    .outputs
                    .iter()
                    .zip(&other.outputs)
                    .all(|(lhs, rhs)| lhs.space() == rhs.space())
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = failure(FACTOR_FAMILY);
        let t = self.host(&self.source, input)?;
        let factors = self
            .kind
            .factorize(&mut Engines::single(engine), &t)
            .map_err(|error| fail(&error))?;
        if factors.len() != self.outputs.len()
            || factors
                .iter()
                .zip(&self.outputs)
                .any(|(factor, staged)| factor.logical_space().space() != staged.space())
        {
            return Err(fail(&format_args!(
                "{} published other factor spaces than it staged",
                self.operation().name()
            )));
        }
        let mut outputs = Vec::with_capacity(factors.len());
        for factor in factors {
            outputs.extend(payload_output(
                into_dense_payload(factor).map_err(|error| fail(&error))?,
            )?);
        }
        Ok(outputs)
    }

    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        self.kind
            .linearize(self, builder, outputs, active, tangent, tol)
    }

    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Option<Result<ProgramValue, SemanticAdError>> {
        self.kind.vjp(self, builder, outputs, cotangents, tol)
    }

    fn pullback(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let engines = &mut Engines::single(engine);
        self.kind
            .pullback(self, engines, outputs, cotangents, tol, log)
    }
}

/// Each coupled sector of a dense payload on `space`, with its contiguous
/// column-major region.
pub(super) fn regions<R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<Arc<[symtn_core::CoupledSectorRegion]>, Error> {
    super::super::numeric::sector_regions(space.space().structure(), space.space().nout())
}

/// Per-coupled-sector entries, sorted by sector for lookup by region.
pub(super) struct Sectors<T>(Vec<(SectorId, T)>);

impl<T> Sectors<T> {
    pub(super) fn new(mut entries: Vec<(SectorId, T)>) -> Self {
        entries.sort_by_key(|(sector, _)| *sector);
        Self(entries)
    }

    /// The entry of `region`'s sector.
    pub(super) fn of(&mut self, region: &symtn_core::CoupledSectorRegion) -> Result<&mut T, Error> {
        let index = self
            .0
            .binary_search_by_key(&region.coupled(), |(key, _)| *key)
            .map_err(|_| Error::Internal("every factor sector is a bond sector"))?;
        Ok(&mut self.0[index].1)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (SectorId, &T)> {
        self.0.iter().map(|(sector, entry)| (*sector, entry))
    }
}

/// The diagonal of `region`'s block in `values` (`rows × cols`,
/// column-major).
pub(super) fn diagonal_entries<'a, D>(
    values: &'a [D],
    region: &symtn_core::CoupledSectorRegion,
) -> impl DoubleEndedIterator<Item = &'a D> + ExactSizeIterator {
    let (start, k) = (region.range().start, region.rows());
    (0..k).map(move |i| &values[start + i * (k + 1)])
}

/// The real parts of `region`'s diagonal: a spectrum, or its cotangent.
pub(super) fn diagonal<D: TensorScalar>(
    values: &[D],
    region: &symtn_core::CoupledSectorRegion,
) -> Vec<f64> {
    diagonal_entries(values, region)
        .map(|value| value.widen_complex().re)
        .collect()
}

/// `(x_ij − conj(x_ji))/2`, the anti-Hermitian part of the column-major
/// `k × k` block `x` at `(i, j)`.
pub(super) fn anti_hermitian<D: TensorScalar>(x: &[D], k: usize, i: usize, j: usize) -> Complex64 {
    (x[i + j * k].widen_complex() - x[j + i * k].widen_complex().conj()) * 0.5
}

/// `|x| < tol ? 0 : 1/x`, MatrixAlgebraKit `inv_safe`
/// (`src/common/safemethods.jl:20`).
pub(super) fn inv_safe(x: f64, tol: f64) -> f64 {
    if x.abs() < tol {
        0.0
    } else {
        x.recip()
    }
}

/// The relative change `ε/(x² + ε)` of a broadened factor above which a
/// [`Caution`] is recorded: one part in a million.
const MATERIAL_BROADENING: f64 = 1e-6;

/// The inverse gap `1/gap` of a term of magnitude `term` under `tol`'s
/// policy, and whether broadening changed it materially (see [`Caution`]).
pub(super) fn inverse_gap(gap: f64, term: f64, tol: FactorizationAdTol) -> (f64, bool) {
    match tol.policy {
        DegeneracyPolicy::Strict => (inv_safe(gap, tol.degeneracy_atol), false),
        DegeneracyPolicy::Broadened { epsilon } => {
            let square = gap * gap;
            let material = gap.abs() >= tol.degeneracy_atol
                && term > tol.gauge_atol
                && epsilon / (square + epsilon) > MATERIAL_BROADENING;
            (gap / (square + epsilon), material)
        }
    }
}

/// One coupled sector's findings of a pullback.
pub(super) struct Finding {
    /// The smallest gap of the sector's spectrum (infinite when it has
    /// none).
    pub(super) smallest_gap: f64,
    /// The largest gauge-dependent cotangent component.
    pub(super) gauge_residual: f64,
    /// Whether broadening changed the factor of a present nondegenerate
    /// term by more than [`MATERIAL_BROADENING`], relatively.
    pub(super) broadened_materially: bool,
    /// Whether a diagonal term `(i, i)` counts toward the gauge residual:
    /// in a cotangent it is the phase gauge of the vector
    /// (MatrixAlgebraKit `src/pullbacks/eigh.jl:25-26`); in a tangent it
    /// is the value's own tangent `δλ_i`, no gauge at all.
    phase: bool,
}

impl Finding {
    pub(super) fn new() -> Self {
        Self {
            smallest_gap: f64::INFINITY,
            gauge_residual: 0.0,
            broadened_materially: false,
            phase: true,
        }
    }

    /// The findings of a tangent: the diagonal is not a gauge direction.
    pub(super) fn of_tangent() -> Self {
        Self {
            phase: false,
            ..Self::new()
        }
    }

    /// `1/(λ_j − λ_i)` under `tol`'s policy for the pair `(i, j)` of
    /// `values` whose anti-Hermitian cotangent component is `a`, recording
    /// the pair's gap, its gauge residual when degenerate, and a material
    /// broadening.
    pub(super) fn inverse_gap(
        &mut self,
        values: &[f64],
        (i, j): (usize, usize),
        a: Complex64,
        tol: FactorizationAdTol,
    ) -> f64 {
        let gap = values[j] - values[i];
        if i != j {
            self.smallest_gap = self.smallest_gap.min(gap.abs());
        }
        if gap.abs() < tol.degeneracy_atol && (self.phase || i != j) {
            self.gauge_residual = self.gauge_residual.max(a.norm());
        }
        // Why the modulus only where it is read: `|a|` is a `hypot` per
        // entry, which `Strict` never reads off a degenerate pair.
        let term = match tol.policy {
            DegeneracyPolicy::Strict => 0.0,
            DegeneracyPolicy::Broadened { .. } => a.norm(),
        };
        let (factor, material) = inverse_gap(gap, term, tol);
        self.broadened_materially |= material;
        factor
    }

    /// Applies `tol`'s policy to `sector`'s findings: `Strict` refuses a
    /// gauge residual above `gauge_atol`, recording the typed error in
    /// `log` and failing as `family`'s executor; `Broadened` records a
    /// [`Caution`] for it or for a material broadening.
    pub(super) fn judge(
        &self,
        family: &'static str,
        operation: &'static str,
        sector: crate::sector::SectorId,
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<()> {
        match tol.policy {
            DegeneracyPolicy::Strict if self.gauge_residual > tol.gauge_atol => {
                let error = Error::GaugeDependentCotangent {
                    operation,
                    sector,
                    magnitude: self.gauge_residual,
                };
                let refused = failure(family)(&error);
                log.fail(error);
                Err(refused)
            }
            DegeneracyPolicy::Broadened { .. } => {
                self.caution(operation, sector, tol, log);
                Ok(())
            }
            DegeneracyPolicy::Strict => Ok(()),
        }
    }

    /// Records a [`Caution`] for `sector` when its gauge residual exceeds
    /// `gauge_atol` or broadening changed a factor materially, under either
    /// policy and never refusing: what a tangent's findings do, because
    /// forward mode cannot know whether the gauge-dependent part reaches
    /// anything downstream. `epsilon` is zero under `Strict`.
    pub(super) fn caution(
        &self,
        operation: &'static str,
        sector: crate::sector::SectorId,
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) {
        if self.gauge_residual <= tol.gauge_atol && !self.broadened_materially {
            return;
        }
        let epsilon = match tol.policy {
            DegeneracyPolicy::Strict => 0.0,
            DegeneracyPolicy::Broadened { epsilon } => epsilon,
        };
        log.with(|log| {
            log.caution(Caution {
                operation,
                sector,
                smallest_gap: self.smallest_gap,
                epsilon,
                gauge_residual: self.gauge_residual,
            })
        });
    }
}

/// A factorization of a payload, erased over the rule and payload dtype it
/// was recorded with; one output per factor.
#[derive(Clone, Debug)]
pub(super) struct FactorOp {
    map: Arc<dyn PayloadFactor>,
    tol: FactorizationAdTol,
}

/// The pullback of a [`FactorOp`]: inputs every output, then the present
/// output cotangents in output order.
#[derive(Clone, Debug)]
pub(super) struct FactorPullbackOp {
    map: Arc<dyn PayloadFactor>,
    tol: FactorizationAdTol,
    present: Box<[bool]>,
}

pub(super) fn hash_tol(hasher: &mut dyn Hasher, tol: FactorizationAdTol) {
    hasher.write_u64(tol.degeneracy_atol.to_bits());
    hasher.write_u64(tol.rank_atol.to_bits());
    hasher.write_u64(tol.gauge_atol.to_bits());
    match tol.policy {
        DegeneracyPolicy::Strict => hasher.write_u8(0),
        DegeneracyPolicy::Broadened { epsilon } => {
            hasher.write_u8(1);
            hasher.write_u64(epsilon.to_bits());
        }
    }
}

impl ExtensionOp for FactorOp {
    fn family_id(&self) -> &'static str {
        FACTOR_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        self.map.key(hasher);
        hash_tol(hasher, self.tol);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.map.same(&*other.map) && self.tol == other.tol)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        self.map.output_lens().len()
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        Ok(self
            .map
            .output_lens()
            .into_iter()
            .map(|len| (dtype, vec![SymDim::from(len)]))
            .collect())
    }
}

impl SymtnOp for FactorPullbackOp {
    const FAMILY: &'static str = FACTOR_PULLBACK_FAMILY;

    fn arity(&self) -> usize {
        self.present.len() + self.present.iter().filter(|&&present| present).count()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.map.key(hasher);
        hash_tol(hasher, self.tol);
        for &present in self.present.iter() {
            hasher.write_u8(u8::from(present));
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.map.same(&*other.map) && self.tol == other.tol && self.present == other.present
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((
            ctx.input_dtype(0)?,
            vec![SymDim::from(self.map.source_len())],
        ))
    }
}

extension_op!(FactorPullbackOp);

/// The executor of [`FactorOp`]: the untracked factorization, which leases
/// its context from the engine's store.
pub(super) fn execute_factor(
    op: &FactorOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(FACTOR_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.execute(engine, input)
    })
}

/// The executor of [`FactorPullbackOp`].
pub(super) fn execute_factor_pullback(
    op: &FactorPullbackOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != op.arity() {
        return Err(tenferro_tensor::Error::invalid_argument(
            FACTOR_PULLBACK_FAMILY,
            "inputs",
            "every output and one input per present cotangent",
        ));
    }
    let (outputs, rest) = inputs.split_at(op.present.len());
    let mut rest = rest.iter();
    let cotangents: Vec<Option<&TensorRead<'_>>> = op
        .present
        .iter()
        .map(|&present| if present { rest.next() } else { None })
        .collect();
    // A refusal or caution belongs to the session whose derivative call
    // runs; outside one it would be lost, so the pullback does not run.
    let log = active_log().ok_or_else(|| {
        failure(FACTOR_PULLBACK_FAMILY)(
            &"a factorization pullback runs only inside AdSession::grad, vjp or jvp",
        )
    })?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.pullback(engine, outputs, &cotangents, op.tol, &log)
    })
}

/// The rules of every tracked factorization: the family's composed
/// pushforward and pullback ([`PayloadFactor::linearize`],
/// [`PayloadFactor::vjp`]); without a composed pullback (`svd_compact`),
/// reverse mode through the fused pullback as a direct VJP.
#[derive(Debug)]
pub(super) struct FactorRule;

impl SemanticLinearizeRule for FactorRule {
    fn family_id(&self) -> &'static str {
        FACTOR_FAMILY
    }

    /// MatrixAlgebraKit's pushforward (`src/pushforwards/*`), composed.
    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let Some(op) = request.op().as_any().downcast_ref::<FactorOp>() else {
            return Err(refuse(
                FACTOR_FAMILY,
                SemanticAdRuleRole::Linearize,
                "a factorization in forward mode",
            ));
        };
        let tangents = op.map.linearize(
            builder,
            request.primal_outputs(),
            request.active_outputs(),
            request.tangent_inputs()[0],
            op.tol,
        )?;
        Ok(SemanticLinearizeResult::new(tangents, []))
    }
}

/// A typed failure while a factorization's rule `role` builds its ops.
pub(super) fn invariant(role: SemanticAdRuleRole, message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: FACTOR_FAMILY,
        role,
        message: message.into(),
    }
}

/// [`Error::UnsupportedAutodiff`] for `operation`, recorded on the running
/// session's log so the derivative call returns it typed.
fn refuse(
    family_id: &'static str,
    role: SemanticAdRuleRole,
    operation: &'static str,
) -> SemanticAdError {
    if let Some(log) = active_log() {
        log.fail(unsupported(operation));
    }
    SemanticAdError::Unsupported {
        family_id,
        role,
        message: operation.into(),
    }
}

/// The rules of a fused factorization pullback, which refuse: the fused
/// MatrixAlgebraKit kernel has no derivative of its own, so a derivative
/// through a factorization that pulls back through it is first order only,
/// and a second one is refused rather than computed without the pullback's
/// dependence on the factors.
#[derive(Debug)]
pub(super) struct FactorPullbackRule;

impl FactorPullbackRule {
    fn refuse(op: &dyn ExtensionOp, role: SemanticAdRuleRole) -> SemanticAdError {
        let operation = op
            .as_any()
            .downcast_ref::<FactorPullbackOp>()
            .map_or("a factorization at second order", |op| {
                op.map.operation().second_order()
            });
        refuse(FACTOR_PULLBACK_FAMILY, role, operation)
    }
}

impl SemanticLinearizeRule for FactorPullbackRule {
    fn family_id(&self) -> &'static str {
        FACTOR_PULLBACK_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        _: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        Err(Self::refuse(request.op(), SemanticAdRuleRole::Linearize))
    }
}

impl SemanticPrimalVjpRule for FactorPullbackRule {
    fn family_id(&self) -> &'static str {
        FACTOR_PULLBACK_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        _: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        Err(Self::refuse(request.op(), SemanticAdRuleRole::PrimalVjp))
    }
}

impl SemanticPrimalVjpRule for FactorRule {
    fn family_id(&self) -> &'static str {
        FACTOR_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_outputs()
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = request
            .op()
            .as_any()
            .downcast_ref::<FactorOp>()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: FACTOR_FAMILY,
                role: SemanticAdRuleRole::LinearTranspose,
                message: "symtn rule received another family's payload".into(),
            })?;
        let cotangents = request.cotangent_outputs();
        if !request.active_inputs()[0]
            || cotangents
                .iter()
                .all(|cotangent| matches!(cotangent, AdValue::Absent))
        {
            return Ok(Box::new([AdValue::Absent]));
        }
        let mut inputs = (0..cotangents.len())
            .map(|index| request.primal_output_value(index))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(delta) = op.map.vjp(builder, &inputs, cotangents, op.tol) {
            return Ok(Box::new([AdValue::Value(delta?)]));
        }
        for cotangent in cotangents {
            if let AdValue::Value(value) = cotangent {
                inputs.push(*value);
            }
        }
        let pullback = FactorPullbackOp {
            map: Arc::clone(&op.map),
            tol: op.tol,
            present: cotangents
                .iter()
                .map(|cotangent| matches!(cotangent, AdValue::Value(_)))
                .collect(),
        };
        Ok(Box::new([AdValue::Value(emit(
            builder, pullback, &inputs,
        )?)]))
    }
}
