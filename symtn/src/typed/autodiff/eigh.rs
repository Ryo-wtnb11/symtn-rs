//! Tracked `eigh_full`: one extension op whose executor runs the untracked
//! Hermitian eigendecomposition, and MatrixAlgebraKit's `eigh_pullback!`
//! applied to every coupled sector in one pullback op. Reverse mode only.

use num_complex::Complex64;

use super::*;

pub(super) const EIGH_FAMILY: &str = "symtn.eigh_full.v1";
pub(super) const EIGH_PULLBACK_FAMILY: &str = "symtn.eigh_full_pullback.v1";

impl<R, D> FactorExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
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
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
    ) -> Result<Qr<TensorMap<R, D, Self>>, FacadeError<R>> {
        Err(unsupported("qr_compact").into())
    }

    fn svd_compact(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
    ) -> Result<Svd<TensorMap<R, D, Self>>, FacadeError<R>> {
        Err(unsupported("svd_compact").into())
    }

    fn eigh_full(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D, Self>>, FacadeError<R>> {
        record_eigh(engines, t, hermitian_tol)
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

/// Records `eigh_full` of `t`'s current split as [`EighOp`]: the factor
/// spaces are staged from the structure by the compact-factor plan the
/// untracked call builds them with, and the executor runs the untracked
/// decomposition. `d` is a dense tracked tensor (a tracked payload is
/// dense), the eigenvalues on its diagonal.
fn record_eigh<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    hermitian_tol: HermitianTol,
) -> Result<Eigh<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    admit_host_engine(engines)?;
    let state = engines.ad_state().ok_or_else(|| {
        Error::InvalidArgument(
            "a tracked tensor runs only with its AdSession as the execution context".into(),
        )
    })?;
    let tol = state.factorization_tol.ok_or_else(|| {
        Error::InvalidArgument(
            "a tracked factorization needs AdSession::set_factorization_tol first".into(),
        )
    })?;
    let source = t.logical_space().clone();
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    // The untracked call's admission, in its order, before anything is
    // recorded: the executor then fails only where the solver does.
    let family = symtn_matrixalgebra::seam::EndomorphismFamily::EighFull;
    family
        .require_endomorphism(source.space().homspace())
        .map_err(Error::from)?;
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(&source)
        .map_err(map_error)?;
    symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(plan.source_regions(), family)
        .map_err(Error::from)?;
    {
        let value = payload(t)?;
        let guard = value.value().map_err(ad_error)?;
        let data = guard.as_slice::<D>().map_err(ad_error)?;
        symtn_matrixalgebra::seam::require_finite_eigh_input(data).map_err(Error::from)?;
        symtn_matrixalgebra::seam::validate_hermitian_regions(
            data,
            plan.source_regions(),
            hermitian_tol,
        )
        .map_err(Error::from)?;
    }
    let v_space = plan.left_space(&source).map_err(Error::from)?;
    let d_space = plan.bond_space::<R::Mode, R>(&source).map_err(map_error)?;
    let map = EighMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        d_space: d_space.clone(),
        v_space: v_space.clone(),
        hermitian_tol,
        dtype: std::marker::PhantomData,
    };
    let op = EighOp {
        map: Arc::new(map),
        tol,
    };
    let mut outputs = apply_eager(ad_engine(engines)?, Arc::new(op), &[payload(t)?])
        .map_err(ad_error)?
        .into_iter();
    let (Some(d), Some(v)) = (outputs.next(), outputs.next()) else {
        return Err(Error::Internal("eigh_full returns d and v").into());
    };
    Ok(Eigh {
        d: t.published(d_space, Tracked { value: d }),
        v: t.published(v_space, Tracked { value: v }),
    })
}

/// `eigh_full` of a payload on `source`, publishing `d` (dense) on
/// `d_space` and `v` on `v_space`.
struct EighMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    d_space: BoundDynamicFusionMapSpace<R>,
    v_space: BoundDynamicFusionMapSpace<R>,
    hermitian_tol: HermitianTol,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for EighMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EighMap")
            .field("hermitian_tol", &self.hermitian_tol)
            .finish_non_exhaustive()
    }
}

/// What [`EighOp`] and [`EighPullbackOp`] need of their rule-typed map.
trait PayloadEigh: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    /// The lengths of the `d`, `v` and source payloads.
    fn lens(&self) -> [usize; 3];

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn PayloadEigh) -> bool;

    /// The untracked `eigh_full` of `input`: `[d, v]`.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;

    /// MatrixAlgebraKit's pullback from `d`, `v` and their cotangents. A
    /// refused cotangent ([`Error::GaugeDependentCotangent`]) and every
    /// [`Caution`] go to `log`, the running session's.
    fn pullback(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        inputs: PullbackInputs<'_, '_>,
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;
}

/// The inputs of one [`EighPullbackOp`] execution.
struct PullbackInputs<'a, 'b> {
    d: &'a TensorRead<'b>,
    v: &'a TensorRead<'b>,
    delta_d: Option<&'a TensorRead<'b>>,
    delta_v: Option<&'a TensorRead<'b>>,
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

/// One coupled sector's middle factor of the pullback.
struct Middle {
    smallest_gap: f64,
    gauge_residual: f64,
    /// Whether broadening changed the factor of a present nondegenerate
    /// term by more than [`MATERIAL_BROADENING`], relatively.
    broadened_materially: bool,
}

/// MatrixAlgebraKit `check_and_prepare_eigh_cotangents`
/// (`src/pullbacks/eigh.jl:1-44`) on one sector, in place: `x = V†ΔV`
/// (column-major `n × n`) becomes `VᴴΔAV = a(x) ∘ F + diag(Re ΔD)`, where
/// `a(x) = (x − x†)/2` and `F_ij = 1/(λ_j − λ_i)` under the policy. Returns
/// the gauge residual, the largest `|a(x)_ij|` on pairs with
/// `|λ_j − λ_i| < degeneracy_atol` (the diagonal phase included, `eigh.jl:
/// 26-27`), and whether broadening changed a factor materially (see
/// [`Caution`]).
fn middle(
    x: &mut [Complex64],
    eigenvalues: &[f64],
    delta_d: Option<&[f64]>,
    tol: FactorizationAdTol,
) -> Middle {
    let n = eigenvalues.len();
    let mut out = Middle {
        smallest_gap: f64::INFINITY,
        gauge_residual: 0.0,
        broadened_materially: false,
    };
    for j in 0..n {
        for i in 0..=j {
            let (ij, ji) = (i + j * n, j + i * n);
            let a = (x[ij] - x[ji].conj()) * 0.5;
            let gap = eigenvalues[j] - eigenvalues[i];
            if i != j {
                out.smallest_gap = out.smallest_gap.min(gap.abs());
            }
            if gap.abs() < tol.degeneracy_atol {
                out.gauge_residual = out.gauge_residual.max(a.norm());
            }
            let factor = match tol.policy {
                DegeneracyPolicy::Strict => inv_safe(gap, tol.degeneracy_atol),
                DegeneracyPolicy::Broadened { epsilon } => {
                    let square = gap * gap;
                    out.broadened_materially |= gap.abs() >= tol.degeneracy_atol
                        && a.norm() > tol.gauge_atol
                        && epsilon / (square + epsilon) > MATERIAL_BROADENING;
                    gap / (square + epsilon)
                }
            };
            // `a` is anti-Hermitian and `F` antisymmetric, so `a ∘ F` is
            // Hermitian: entry `ji` is the conjugate of entry `ij`.
            let value = a * factor;
            x[ij] = value;
            x[ji] = value.conj();
        }
        x[j + j * n] = Complex64::new(delta_d.map_or(0.0, |d| d[j]), 0.0);
    }
    out
}

impl<R, D> EighMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn host(&self, space: &BoundDynamicFusionMapSpace<R>, data: &[D]) -> TensorMap<R, D> {
        TensorMap {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(space.clone(), data.to_vec())),
        }
    }

    /// Each coupled sector of a dense `bond <- bond` payload on `space`,
    /// with its region.
    fn regions(
        space: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<Arc<[symtn_core::CoupledSectorRegion]>, Error> {
        super::super::numeric::sector_regions(space.space().structure(), space.space().nout())
    }
}

impl<R, D> PayloadEigh for EighMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn lens(&self) -> [usize; 3] {
        [
            self.d_space.space().required_len(),
            self.v_space.space().required_len(),
            self.source.space().required_len(),
        ]
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        for len in self.lens() {
            hasher.write_usize(len);
        }
        hasher.write_usize(self.source.space().nout());
    }

    fn same(&self, other: &dyn PayloadEigh) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.hermitian_tol == other.hermitian_tol
                && self.source.space() == other.source.space()
                && self.d_space.space() == other.d_space.space()
                && self.v_space.space() == other.v_space.space()
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = |error: &dyn std::fmt::Display| {
            tenferro_tensor::Error::backend_failure(EIGH_FAMILY, error.to_string())
        };
        let engines = &mut Engines::single(engine);
        let t = self.host(&self.source, input.as_slice::<D>()?);
        let nout = self.source.space().nout();
        let rows: Vec<usize> = (0..nout).collect();
        let cols: Vec<usize> = (nout..self.source.space().rank()).collect();
        let Eigh { d, v } = t
            .eigh_full(&mut *engines, &rows, &cols, self.hermitian_tol)
            .map_err(|error| fail(&error))?;
        let d = d.materialize(&mut *engines).map_err(|error| fail(&error))?;
        if d.logical_space().space() != self.d_space.space()
            || v.logical_space().space() != self.v_space.space()
        {
            return Err(fail(
                &"eigh_full published other factor spaces than it staged",
            ));
        }
        let mut outputs = payload_output(into_dense_payload(d).map_err(|error| fail(&error))?)?;
        outputs.extend(payload_output(
            into_dense_payload(v).map_err(|error| fail(&error))?,
        )?);
        Ok(outputs)
    }

    /// MatrixAlgebraKit's `eigh_pullback!` (`src/pullbacks/eigh.jl:67-104`)
    /// on every coupled sector, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:29-44`, `foreachblock`):
    /// `ΔA_c = V_c (a(V_c†ΔV_c) ∘ F + diag(Re ΔD_c)) V_c†`, with `F` from
    /// [`middle`]. The two products run as `compose` over all sectors at
    /// once. Every factor keeps the source's coupled sectors, so TensorKit's
    /// `dim(c)` weights are equal on the input and output sides and cancel:
    /// the blockwise rule is the adjoint in TensorKit's metric.
    fn pullback(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        inputs: PullbackInputs<'_, '_>,
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = |error: &dyn std::fmt::Display| {
            tenferro_tensor::Error::backend_failure(EIGH_PULLBACK_FAMILY, error.to_string())
        };
        let engines = &mut Engines::single(engine);
        let v = self.host(&self.v_space, inputs.v.as_slice::<D>()?);
        let d = inputs.d.as_slice::<D>()?;
        let v_adjoint = v.adjoint(&mut *engines).map_err(|error| fail(&error))?;
        // `x = V†ΔV` on `bond <- bond`, or zero there without a `ΔV`.
        let x = match inputs.delta_v {
            Some(delta_v) => {
                let delta_v = self.host(&self.v_space, delta_v.as_slice::<D>()?);
                v_adjoint
                    .compose(&mut *engines, &delta_v)
                    .map_err(|error| fail(&error))?
            }
            None => self.host(&self.d_space, &vec![D::zero(); d.len()]),
        };
        if x.logical_space().space() != self.d_space.space() {
            return Err(fail(&"V†ΔV lives on the eigenvalue bond"));
        }
        let delta_d = inputs
            .delta_d
            .map(|input| input.as_slice::<D>())
            .transpose()?;
        let mut data = x.dense_data().map_err(|error| fail(&error))?.to_vec();
        for region in Self::regions(&self.d_space)
            .map_err(|error| fail(&error))?
            .iter()
        {
            let (range, n) = (region.range(), region.rows());
            let diagonal = |values: &[D]| -> Vec<f64> {
                (0..n)
                    .map(|i| values[range.start + i * (n + 1)].widen_complex().re)
                    .collect()
            };
            let eigenvalues = diagonal(d);
            let delta_d = delta_d.map(diagonal);
            let mut block: Vec<Complex64> = data[range.clone()]
                .iter()
                .map(|x| x.widen_complex())
                .collect();
            let found = middle(&mut block, &eigenvalues, delta_d.as_deref(), tol);
            match tol.policy {
                DegeneracyPolicy::Strict if found.gauge_residual > tol.gauge_atol => {
                    let error = Error::GaugeDependentCotangent {
                        operation: "eigh_full",
                        sector: region.coupled(),
                        magnitude: found.gauge_residual,
                    };
                    let failure = fail(&error);
                    log.fail(error);
                    return Err(failure);
                }
                DegeneracyPolicy::Broadened { epsilon }
                    if found.gauge_residual > tol.gauge_atol || found.broadened_materially =>
                {
                    log.with(|log| {
                        log.caution(Caution {
                            operation: "eigh_full",
                            sector: region.coupled(),
                            smallest_gap: found.smallest_gap,
                            epsilon,
                            gauge_residual: found.gauge_residual,
                        })
                    });
                }
                _ => {}
            }
            for (slot, value) in data[range].iter_mut().zip(block) {
                *slot = <D as FactorScalar>::from_complex64(value);
            }
        }
        let middle = x.with_data(data);
        let delta_a = v
            .compose(&mut *engines, &middle)
            .and_then(|vm| vm.compose(&mut *engines, &v_adjoint))
            .map_err(|error| fail(&error))?;
        if delta_a.logical_space().space() != self.source.space() {
            return Err(fail(&"the eigh_full pullback lands on the source space"));
        }
        payload_output(into_dense_payload(delta_a).map_err(|error| fail(&error))?)
    }
}

/// `eigh_full` of a payload, erased over the rule and payload dtype it was
/// recorded with; two outputs, `d` and `v`.
#[derive(Clone, Debug)]
pub(super) struct EighOp {
    map: Arc<dyn PayloadEigh>,
    tol: FactorizationAdTol,
}

/// The pullback of an [`EighOp`]: inputs `d`, `v`, then the present
/// cotangents of `d` and `v`, in that order.
#[derive(Clone, Debug)]
pub(super) struct EighPullbackOp {
    map: Arc<dyn PayloadEigh>,
    tol: FactorizationAdTol,
    delta_d: bool,
    delta_v: bool,
}

fn hash_tol(hasher: &mut dyn Hasher, tol: FactorizationAdTol) {
    hasher.write_u64(tol.degeneracy_atol.to_bits());
    hasher.write_u64(tol.gauge_atol.to_bits());
    match tol.policy {
        DegeneracyPolicy::Strict => hasher.write_u8(0),
        DegeneracyPolicy::Broadened { epsilon } => {
            hasher.write_u8(1);
            hasher.write_u64(epsilon.to_bits());
        }
    }
}

impl ExtensionOp for EighOp {
    fn family_id(&self) -> &'static str {
        EIGH_FAMILY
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
        2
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
        let [d, v, _] = self.map.lens();
        Ok(vec![
            (dtype, vec![SymDim::from(d)]),
            (dtype, vec![SymDim::from(v)]),
        ])
    }
}

impl SymtnOp for EighPullbackOp {
    const FAMILY: &'static str = EIGH_PULLBACK_FAMILY;

    fn arity(&self) -> usize {
        2 + usize::from(self.delta_d) + usize::from(self.delta_v)
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.map.key(hasher);
        hash_tol(hasher, self.tol);
        hasher.write_u8(u8::from(self.delta_d));
        hasher.write_u8(u8::from(self.delta_v));
    }

    fn same(&self, other: &Self) -> bool {
        self.map.same(&*other.map)
            && self.tol == other.tol
            && self.delta_d == other.delta_d
            && self.delta_v == other.delta_v
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        let [_, _, source] = self.map.lens();
        Ok((ctx.input_dtype(0)?, vec![SymDim::from(source)]))
    }
}

extension_op!(EighPullbackOp);

/// The executor of [`EighOp`]: the untracked `eigh_full`, which leases its
/// context from the engine's store.
pub(super) fn execute_eigh(
    op: &EighOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(EIGH_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.execute(engine, input)
    })
}

/// The executor of [`EighPullbackOp`].
pub(super) fn execute_eigh_pullback(
    op: &EighPullbackOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let (d, v, rest) = match inputs {
        [d, v, rest @ ..] if rest.len() == op.arity() - 2 => (d, v, rest),
        _ => {
            return Err(tenferro_tensor::Error::invalid_argument(
                EIGH_PULLBACK_FAMILY,
                "inputs",
                "d, v and one input per present cotangent",
            ))
        }
    };
    let mut rest = rest.iter();
    let delta_d = if op.delta_d { rest.next() } else { None };
    let delta_v = if op.delta_v { rest.next() } else { None };
    let inputs = PullbackInputs {
        d,
        v,
        delta_d,
        delta_v,
    };
    // A refusal or caution belongs to the session whose derivative call
    // runs; outside one it would be lost, so the pullback does not run.
    let log = active_log().ok_or_else(|| {
        tenferro_tensor::Error::backend_failure(
            EIGH_PULLBACK_FAMILY,
            "a factorization pullback runs only inside AdSession::grad, vjp or jvp".to_string(),
        )
    })?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.pullback(engine, inputs, op.tol, &log)
    })
}

/// The rules of `eigh_full`: reverse mode through MatrixAlgebraKit's
/// pullback as a direct VJP; forward mode is refused.
#[derive(Debug)]
pub(super) struct EighRule;

impl SemanticLinearizeRule for EighRule {
    fn family_id(&self) -> &'static str {
        EIGH_FAMILY
    }

    /// Forward mode through a factorization is not derived (MatrixAlgebraKit
    /// `src/pushforwards/*` has no symtn counterpart yet).
    fn linearize(
        &self,
        _: SemanticLinearizeRequest<'_>,
        _: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        if let Some(log) = active_log() {
            log.fail(unsupported("eigh_full in forward mode"));
        }
        Err(SemanticAdError::Unsupported {
            family_id: EIGH_FAMILY,
            role: SemanticAdRuleRole::Linearize,
            message: "eigh_full has no forward-mode rule".into(),
        })
    }
}

impl SemanticPrimalVjpRule for EighRule {
    fn family_id(&self) -> &'static str {
        EIGH_FAMILY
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
            .downcast_ref::<EighOp>()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: EIGH_FAMILY,
                role: SemanticAdRuleRole::LinearTranspose,
                message: "symtn rule received another family's payload".into(),
            })?;
        let cotangents = request.cotangent_outputs();
        let (delta_d, delta_v) = (cotangents[0], cotangents[1]);
        if !request.active_inputs()[0]
            || matches!((delta_d, delta_v), (AdValue::Absent, AdValue::Absent))
        {
            return Ok(Box::new([AdValue::Absent]));
        }
        let mut inputs = vec![
            request.primal_output_value(0)?,
            request.primal_output_value(1)?,
        ];
        for cotangent in [delta_d, delta_v] {
            if let AdValue::Value(value) = cotangent {
                inputs.push(value);
            }
        }
        let pullback = EighPullbackOp {
            map: Arc::clone(&op.map),
            tol: op.tol,
            delta_d: matches!(delta_d, AdValue::Value(_)),
            delta_v: matches!(delta_v, AdValue::Value(_)),
        };
        Ok(Box::new([AdValue::Value(emit(
            builder, pullback, &inputs,
        )?)]))
    }
}
