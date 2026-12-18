//! Tracked `eigh_full`: the untracked Hermitian eigendecomposition, and
//! MatrixAlgebraKit's `eigh_pullback!` applied to every coupled sector in
//! one pullback op ([`super::factor`]).

use super::factor::{
    anti_hermitian, check_payload, current_split, diagonal, record_factor, regions, session_tol,
    FactorKind, FactorMap, FactorOperation, Finding,
};
use super::*;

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
    let source = t.logical_space();
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    // The untracked call's input checks, in its order, before anything is
    // recorded (the engine is admitted when the op records, after them):
    // the executor then fails only where the solver does.
    let family = symtn_matrixalgebra::seam::EndomorphismFamily::EighFull;
    family
        .require_endomorphism(source.space().homspace())
        .map_err(Error::from)?;
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(source)
        .map_err(map_error)?;
    symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(plan.source_regions(), family)
        .map_err(Error::from)?;
    check_payload(t, |data| {
        symtn_matrixalgebra::seam::require_finite_eigh_input(data)?;
        let regions = plan.source_regions();
        Ok(symtn_matrixalgebra::seam::validate_hermitian_regions(
            data,
            regions,
            hermitian_tol,
        )?)
    })?;
    let v_space = plan.left_space(source).map_err(Error::from)?;
    let d_space = plan.bond_space::<R::Mode, R>(source).map_err(map_error)?;
    let kind = EighKind { hermitian_tol };
    let [d, v] = record_factor(engines, t, [d_space, v_space], kind, tol)?;
    Ok(Eigh { d, v })
}

/// `eigh_full` under `hermitian_tol`: outputs `d` (dense) and `v`.
struct EighKind {
    hermitian_tol: HermitianTol,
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
            let a = anti_hermitian(x, n, i, j);
            let factor = out.inverse_gap(eigenvalues, (i, j), a, tol);
            // `a` is anti-Hermitian and `F` antisymmetric, so `a ∘ F` is
            // Hermitian: entry `ji` is the conjugate of entry `ij`.
            let value = a * factor;
            x[i + j * n] = value;
            x[j + i * n] = value.conj();
        }
        x[j + j * n] = Complex64::new(delta_d.map_or(0.0, |d| d[j]), 0.0);
    }
    out
}

impl<R, D> FactorKind<R, D> for EighKind
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn operation(&self) -> FactorOperation {
        FactorOperation::EighFull
    }

    fn same(&self, other: &Self) -> bool {
        self.hermitian_tol == other.hermitian_tol
    }

    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>> {
        let (rows, cols) = current_split(t);
        let Eigh { d, v } = t.eigh_full(&mut *engines, &rows, &cols, self.hermitian_tol)?;
        Ok(vec![d.materialize(engines)?, v])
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
        map: &FactorMap<R, D, Self>,
        engines: &mut Engines<'_>,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = failure(FACTOR_PULLBACK_FAMILY);
        let ([d, v], [delta_d, delta_v], [d_space, v_space]) =
            (outputs, cotangents, &map.outputs[..])
        else {
            return Err(fail(&"eigh_full pulls back from d, v and their cotangents"));
        };
        let v = map.host(v_space, v)?;
        let d = d.as_slice::<D>()?;
        let v_adjoint = v.adjoint(&mut *engines).map_err(|error| fail(&error))?;
        // `x = V†ΔV` on `bond <- bond`, or zero there without a `ΔV`.
        let x = match delta_v {
            Some(delta_v) => v_adjoint
                .compose(&mut *engines, &map.host(v_space, delta_v)?)
                .map_err(|error| fail(&error))?,
            None => host(&map.runtime, d_space, vec![D::zero(); d.len()]),
        };
        if x.logical_space().space() != d_space.space() {
            return Err(fail(&"V†ΔV lives on the eigenvalue bond"));
        }
        let delta_d = delta_d.map(|input| input.as_slice::<D>()).transpose()?;
        let mut data = x.dense_data().map_err(|error| fail(&error))?.to_vec();
        for region in regions(d_space).map_err(|error| fail(&error))?.iter() {
            let range = region.range();
            let eigenvalues = diagonal(d, region);
            let delta_d = delta_d.map(|delta_d| diagonal(delta_d, region));
            let mut block: Vec<Complex64> = data[range.clone()]
                .iter()
                .map(|x| x.widen_complex())
                .collect();
            let found = middle(&mut block, &eigenvalues, delta_d.as_deref(), tol);
            found.judge(
                FACTOR_PULLBACK_FAMILY,
                "eigh_full",
                region.coupled(),
                tol,
                log,
            )?;
            for (slot, value) in data[range].iter_mut().zip(block) {
                *slot = <D as FactorScalar>::from_complex64(value);
            }
        }
        let middle = x.with_data(data);
        let delta_a = v
            .compose(&mut *engines, &middle)
            .and_then(|vm| vm.compose(&mut *engines, &v_adjoint));
        finish(FACTOR_PULLBACK_FAMILY, delta_a, &map.source)
    }
}
