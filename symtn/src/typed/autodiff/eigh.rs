//! Tracked `eigh_full`: the untracked Hermitian eigendecomposition, and
//! MatrixAlgebraKit's `eigh_pullback!` applied to every coupled sector in
//! one pullback op ([`super::factor`]).

use num_complex::Complex64;

use super::*;

use super::factor::{
    forward_failure, inverse_gap, pullback_failure, record_factor, regions, session_tol, Finding,
    PayloadFactor,
};

/// Records `eigh_full` of `t`'s current split as one factorization op: the factor
/// spaces are staged from the structure by the compact-factor plan the
/// untracked call builds them with, and the executor runs the untracked
/// decomposition. `d` is a dense tracked tensor (a tracked payload is
/// dense), the eigenvalues on its diagonal.
pub(super) fn record_eigh<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    hermitian_tol: HermitianTol,
) -> Result<Eigh<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    let tol = session_tol(engines)?;
    let source = t.logical_space().clone();
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    // The untracked call's input checks, in its order, before anything is
    // recorded (the engine is admitted when the op records, after them):
    // the executor then fails only where the solver does.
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
    let [d, v] = record_factor(engines, payload(t)?, Arc::new(map), tol)?;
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
) -> Finding {
    let n = eigenvalues.len();
    let mut out = Finding::new();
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
            let (factor, material) = inverse_gap(gap, a.norm(), tol);
            out.broadened_materially |= material;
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

impl<R, D> PayloadFactor for EighMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn operation(&self) -> &'static str {
        "eigh_full"
    }

    fn output_lens(&self) -> Vec<usize> {
        vec![
            self.d_space.space().required_len(),
            self.v_space.space().required_len(),
        ]
    }

    fn source_len(&self) -> usize {
        self.source.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(0);
        for len in self.output_lens() {
            hasher.write_usize(len);
        }
        hasher.write_usize(self.source_len());
        hasher.write_usize(self.source.space().nout());
    }

    fn same(&self, other: &dyn PayloadFactor) -> bool {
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
        let fail = forward_failure;
        let engines = &mut Engines::single(engine);
        let t = host(&self.runtime, &self.source, input.as_slice::<D>()?.to_vec());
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
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = pullback_failure;
        let engines = &mut Engines::single(engine);
        let ([d, v], [delta_d, delta_v]) = (outputs, cotangents) else {
            return Err(fail(&"eigh_full pulls back from d, v and their cotangents"));
        };
        let v = host(&self.runtime, &self.v_space, v.as_slice::<D>()?.to_vec());
        let d = d.as_slice::<D>()?;
        let v_adjoint = v.adjoint(&mut *engines).map_err(|error| fail(&error))?;
        // `x = V†ΔV` on `bond <- bond`, or zero there without a `ΔV`.
        let x = match delta_v {
            Some(delta_v) => {
                let delta_v = delta_v.as_slice::<D>()?.to_vec();
                let delta_v = host(&self.runtime, &self.v_space, delta_v);
                v_adjoint
                    .compose(&mut *engines, &delta_v)
                    .map_err(|error| fail(&error))?
            }
            None => host(&self.runtime, &self.d_space, vec![D::zero(); d.len()]),
        };
        if x.logical_space().space() != self.d_space.space() {
            return Err(fail(&"V†ΔV lives on the eigenvalue bond"));
        }
        let delta_d = delta_d.map(|input| input.as_slice::<D>()).transpose()?;
        let mut data = x.dense_data().map_err(|error| fail(&error))?.to_vec();
        for region in regions(&self.d_space).map_err(|error| fail(&error))?.iter() {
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
            found.judge("eigh_full", region.coupled(), tol, log)?;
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
