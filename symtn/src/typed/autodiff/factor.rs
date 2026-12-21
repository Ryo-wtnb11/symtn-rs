//! The tracked factorizations: one extension op whose executor runs the
//! untracked decomposition, and its derivative rules. Each factorization
//! supplies a [`PayloadFactor`]; the op, its executor, the rule and the
//! degeneracy policy are shared. Every family emits MatrixAlgebraKit's
//! pushforward and pullback as tracked ops, so their derivatives
//! differentiate again.

use num_complex::Complex64;
use symtn_dense::{DenseView, DenseViewMut};
use symtn_operations::DenseBlockScalar;

use super::spectral::Check;
use super::*;

pub(super) const FACTOR_FAMILY: &str = "symtn.factorization.v1";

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
            // The compact SVD of `t`'s value, which the recorded op takes as
            // constants: the op differentiates it from `t` itself.
            let value = untracked(t, payload(t)?)?;
            let (rows, cols) = current_split(&value);
            let Svd { u, s, vh } = value.svd_compact(&mut *engines, &rows, &cols)?;
            let compact = Svd {
                u,
                s: s.materialize(&mut *engines)?,
                vh,
            };
            // The kept set is discrete: it is decided on the detached spectrum.
            let spectra = compact.s.diagview(&mut *engines)?;
            let found = compact.s.domain()[0].find_truncated(&spectra, truncation)?;
            let kept = super::svd::record_trunc(engines, t, compact, &found.selection)?;
            Ok((kept, found))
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

impl<R, D> PolarExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn left_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<LeftPolar<TensorMap<R, D, Self>>, FacadeError<R>> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let [w, p] = super::polar::record_polar(engines, t, false)?;
            Ok(LeftPolar { w, p })
        })
    }

    fn right_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RightPolar<TensorMap<R, D, Self>>, FacadeError<R>> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let [p, wh] = super::polar::record_polar(engines, t, true)?;
            Ok(RightPolar { p, wh })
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
    let map = FactorMap::new(
        t.runtime.clone(),
        t.logical_space().clone(),
        outputs.to_vec(),
        kind,
    );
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
    LeftPolar = 4,
    RightPolar = 5,
}

impl FactorOperation {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::EighFull => "eigh_full",
            Self::SvdCompact => "svd_compact",
            Self::QrCompact => "qr_compact",
            Self::LqCompact => "lq_compact",
            Self::LeftPolar => "left_polar",
            Self::RightPolar => "right_polar",
        }
    }
}

/// What [`FactorOp`] needs of a factorization's rule-typed map.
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
    /// present), emitted as tracked ops.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError>;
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

impl<R, D, K> FactorMap<R, D, K> {
    pub(super) fn new(
        runtime: Runtime,
        source: BoundDynamicFusionMapSpace<R>,
        outputs: Vec<BoundDynamicFusionMapSpace<R>>,
        kind: K,
    ) -> Self {
        Self {
            runtime,
            source,
            outputs,
            kind,
            dtype: std::marker::PhantomData,
        }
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
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError>;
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
    ) -> Result<ProgramValue, SemanticAdError> {
        self.kind.vjp(self, builder, outputs, cotangents, tol)
    }
}

/// Each coupled sector of a dense payload on `space`, with its contiguous
/// column-major region.
pub(super) fn regions<R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<Arc<[symtn_core::CoupledSectorRegion]>, Error> {
    super::super::numeric::sector_regions(space.space().structure(), space.space().nout())
}

/// `regions` looked up by coupled sector: one sort, then a binary search per
/// lookup, so joining two region lists is `O(S log S)` rather than a scan
/// per sector.
pub(super) struct ByCoupled<'a> {
    regions: &'a [symtn_core::CoupledSectorRegion],
    order: Vec<(crate::sector::SectorId, usize)>,
}

impl<'a> ByCoupled<'a> {
    pub(super) fn new(regions: &'a [symtn_core::CoupledSectorRegion]) -> Self {
        let mut order: Vec<_> = regions
            .iter()
            .enumerate()
            .map(|(index, region)| (region.coupled(), index))
            .collect();
        order.sort_unstable();
        Self { regions, order }
    }

    pub(super) fn get(
        &self,
        coupled: crate::sector::SectorId,
    ) -> Option<&'a symtn_core::CoupledSectorRegion> {
        let at = self
            .order
            .binary_search_by_key(&coupled, |&(sector, _)| sector)
            .ok()?;
        Some(&self.regions[self.order[at].1])
    }
}

/// The log a checked op of `family` judges into: the running derivative
/// call's, without which a refusal or caution would be lost, so the op does
/// not run.
pub(super) fn checked_log(
    family: &'static str,
    check: Check,
) -> tenferro_tensor::Result<Option<LogHandle>> {
    match check {
        Check::None => Ok(None),
        Check::Cotangent | Check::Tangent => active_log().map(Some).ok_or_else(|| {
            failure(family)(&"a checked op runs only inside AdSession::grad, vjp or jvp")
        }),
    }
}

/// Judges `finding` of `sector` into `log` as `check` asks: a cotangent's
/// refused under `Strict` and cautioned under `Broadened`, a tangent's
/// cautioned under either.
pub(super) fn judge(
    family: &'static str,
    log: &LogHandle,
    check: Check,
    finding: &Finding,
    operation: &'static str,
    sector: crate::sector::SectorId,
    tol: FactorizationAdTol,
) -> tenferro_tensor::Result<()> {
    match check {
        Check::Cotangent => finding.judge(family, operation, sector, tol, log),
        Check::Tangent => {
            finding.caution(operation, sector, tol, log);
            Ok(())
        }
        Check::None => Ok(()),
    }
}

/// The four flag combinations of [`product`], by `2 a_adjoint + b_adjoint`.
pub(super) fn product_configs() -> [symtn_dense::DenseDotConfig; 4] {
    [(false, false), (false, true), (true, false), (true, true)].map(|(a, b)| {
        symtn_dense::DenseDotConfig::new(
            vec![usize::from(!a)],
            vec![usize::from(b)],
            Vec::new(),
            Vec::new(),
        )
        .with_conjugation(a, b)
    })
}

/// `op(a) · op(b)` into `dst` for column-major blocks `a` (`[rows, cols]`)
/// and `b` (`[rows, cols]` with leading dimension `ld`, so a sub-block of a
/// larger one), `op` the adjoint where flagged, one `dot_general` with every
/// operand view over its own block; `dst` (zero on entry) is left as it is
/// when the product is empty.
pub(super) fn product<D: TensorScalar + DenseBlockScalar>(
    engine: &mut dyn tenferro_tensor::Engine,
    executor: &mut (dyn symtn_dense::DenseExecutor + Send),
    configs: &[symtn_dense::DenseDotConfig; 4],
    (a, [a_rows, a_cols], a_adjoint): (&[D], [usize; 2], bool),
    (b, [b_rows, b_cols], b_ld, b_adjoint): (&[D], [usize; 2], usize, bool),
    dst: &mut [D],
) -> Result<(), symtn_dense::DenseError> {
    let (rows, inner) = if a_adjoint {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let cols = if b_adjoint { b_rows } else { b_cols };
    if rows == 0 || cols == 0 || inner == 0 {
        return Ok(());
    }
    let config = &configs[2 * usize::from(a_adjoint) + usize::from(b_adjoint)];
    let (a_shape, a_strides) = ([a_rows, a_cols], [1, a_rows]);
    let (b_shape, b_strides) = ([b_rows, b_cols], [1, b_ld]);
    let (dst_shape, dst_strides) = ([rows, cols], [1, rows]);
    let lhs = D::dense_read(DenseView::new(a, &a_shape, &a_strides, 0)?);
    let rhs = D::dense_read(DenseView::new(b, &b_shape, &b_strides, 0)?);
    let dst = D::dense_write(DenseViewMut::new(dst, &dst_shape, &dst_strides, 0)?);
    executor.dot_general_into(engine, dst, lhs, rhs, config)
}

/// `(x_ij − conj(x_ji))/2`, the anti-Hermitian part of the column-major
/// `k × k` block `x` at `(i, j)`.
pub(super) fn anti_hermitian<D: TensorScalar>(x: &[D], k: usize, i: usize, j: usize) -> Complex64 {
    (x[i + j * k].widen_complex() - x[j + i * k].widen_complex().conj()) * 0.5
}

/// `|x| < tol ? 0 : 1/x`, MatrixAlgebraKit `inv_safe`
/// (`src/common/safemethods.jl:20`).
fn inv_safe(x: f64, tol: f64) -> f64 {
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

/// The rules of every tracked factorization: the family's composed
/// pushforward and pullback ([`PayloadFactor::linearize`],
/// [`PayloadFactor::vjp`]).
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
        let op =
            payload_of::<FactorOp>(request.op(), FACTOR_FAMILY, SemanticAdRuleRole::Linearize)?;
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
        let op =
            payload_of::<FactorOp>(request.op(), FACTOR_FAMILY, SemanticAdRuleRole::PrimalVjp)?;
        let cotangents = request.cotangent_outputs();
        if !request.active_inputs()[0]
            || cotangents
                .iter()
                .all(|cotangent| matches!(cotangent, AdValue::Absent))
        {
            return Ok(Box::new([AdValue::Absent]));
        }
        let outputs = (0..cotangents.len())
            .map(|index| request.primal_output_value(index))
            .collect::<Result<Vec<_>, _>>()?;
        let delta = op.map.vjp(builder, &outputs, cotangents, op.tol)?;
        Ok(Box::new([AdValue::Value(delta)]))
    }
}
