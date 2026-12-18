//! `SpectralScaleOp`: per coupled sector, `S(X) ∘ G`, the elementwise
//! product of a part `S(X)` of a block (all of it, its Hermitian or its
//! anti-Hermitian part) with a matrix `G` of spectral functions of the
//! tracked spectrum `D`, the real diagonal of a dense payload on the same
//! bond. It is the factor a factorization's derivative rules multiply by:
//! MatrixAlgebraKit's `inv_safe` gap factor `F_ij = 1/(λ_j − λ_i)`
//! (MatrixAlgebraKit 0.6.12
//! `src/pullbacks/eigh.jl:31`, `src/pushforwards/eigh.jl:13`) and sum factor
//! `1/(σ_i + σ_j)` (`src/pullbacks/svd.jl:85`), their derivatives, and the
//! real diagonal `diag(Re X)` (`src/pushforwards/eigh.jl:10`).
//!
//! The family is closed under differentiation: `G` is recomputed from the
//! tracked `D` by the executor, never stored, and the op's rules emit only
//! itself (one order higher toward `D`), `compose` and `combine`, which have
//! rules of their own. So a derivative through it differentiates again.
//!
//! Every block keeps its coupled sector, so TensorKit's `dim(c)` weights
//! are equal on the input and output sides and cancel: each rule below is
//! derived blockwise in the metric `Re tr(A† B)`.

// Why allowed outside tests: the op is recorded only by the factorization
// rules built on it; until they record it, only its tests do.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "recorded only by its tests so far")
)]

use num_complex::Complex64;

use super::contract::ContractOp;
use super::factor::{
    anti_hermitian, diagonal_entries, hash_tol, inv_safe, inverse_gap, regions, Finding,
};
use super::*;

pub(super) const SPECTRAL_SCALE_FAMILY: &str = "symtn.spectral_scale.v1";

/// What multiplies entry `(i, j)` of a sector's block, for the sector's
/// spectrum `λ` (the real diagonal of `D`) and order `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kernel {
    /// `g⁽ᵏ⁾(λ_j − λ_i)` off the diagonal and zero on it, `g` the policy's
    /// inverse: `inv_safe` at `degeneracy_atol` under `Strict`,
    /// `x/(x² + ε)` under `Broadened`.
    ///
    /// Why zero on the diagonal at every order and not `g⁽ᵏ⁾(0)`: `φ_ii =
    /// λ_i − λ_i` does not depend on `D`, so the diagonal of every order's
    /// tangent vanishes identically and order zero is already zero there.
    /// Keeping the broadened `g⁽ᵏ⁾(0) = ±k!/εᵏ⁺¹ᐟ²` would only feed
    /// transposes whose terms cancel exactly in theory but leave rounding
    /// amplified by `1/ε`.
    Diff,
    /// `g⁽ᵏ⁾(λ_i + λ_j)`, `g = inv_safe` at `degeneracy_atol` under either
    /// policy, as MatrixAlgebraKit cuts the sum term (`svd.jl:85`).
    Sum,
    /// `δ_ij`, and the real part taken: `diag(Re X)`. It reads no
    /// spectrum, has no order and takes all of `X` ([`Part::All`]).
    DiagRe,
}

/// The part of `X` the kernel multiplies, taken in the same pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Part {
    All,
    /// `(X + X†)/2`.
    Hermitian,
    /// `(X − X†)/2`.
    AntiHermitian,
}

impl Part {
    /// `S(x)` at `(i, j)` of the column-major `k × k` block `x`.
    fn of<D: TensorScalar>(self, x: &[D], k: usize, (i, j): (usize, usize)) -> Complex64 {
        let at = |i: usize, j: usize| x[i + j * k].widen_complex();
        match self {
            Self::All => at(i, j),
            Self::Hermitian => (at(i, j) + at(j, i).conj()) * 0.5,
            Self::AntiHermitian => anti_hermitian(x, k, i, j),
        }
    }

    /// The Hermitian and anti-Hermitian parts exchanged.
    fn swapped(self) -> Self {
        match self {
            Self::All => Self::All,
            Self::Hermitian => Self::AntiHermitian,
            Self::AntiHermitian => Self::Hermitian,
        }
    }
}

/// What the executor checks on the data, decided statically by the rule
/// that emits the op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Check {
    /// Nothing: every instance a rule of this family emits. Its pairs are
    /// those of the first-order instance in the same program, which judged
    /// them.
    None,
    /// `X` is a cotangent's gauge-dependent part: [`Finding::judge`], so
    /// `Strict` refuses a degenerate pair and `Broadened` cautions.
    Cotangent,
    /// `X` is a tangent: [`Finding::caution`] under either policy, never a
    /// refusal, with the diagonal left out of the gauge residual
    /// ([`Finding::of_tangent`]): `K_ii` is the value's tangent.
    Tangent,
}

/// The semantic parameters of a [`SpectralScaleOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Spectral {
    pub(super) kernel: Kernel,
    pub(super) order: u8,
    pub(super) part: Part,
    pub(super) check: Check,
}

impl Spectral {
    /// Whether `D` is an input.
    fn reads_spectrum(self) -> bool {
        self.kernel != Kernel::DiagRe
    }

    /// `diag(Re ·)`, unchecked.
    fn diag_re() -> Self {
        Self {
            kernel: Kernel::DiagRe,
            order: 0,
            part: Part::All,
            check: Check::None,
        }
    }

    /// Whether `G` is antisymmetric, `G_ji = −G_ij`: the `Diff` kernel at an
    /// even order, since every `g` is odd, `g(−x) = −g(x)` (the `Strict`
    /// cut is symmetric in `x`), so `g⁽ᵏ⁾` has parity `(−1)ᵏ⁺¹`.
    fn antisymmetric(self) -> bool {
        self.kernel == Kernel::Diff && self.order.is_multiple_of(2)
    }

    /// The transpose toward `X`. With `G` real, `Re⟨Δ, S(X) ∘ G⟩ =
    /// Re⟨S(Δ ∘ G), X⟩` because `S` is self-adjoint (`X ↦ X†` is), and
    /// `S(Δ ∘ G) = S'(Δ) ∘ G` where `S' = S` for a symmetric `G` and the
    /// Hermitian and anti-Hermitian parts exchange for an antisymmetric one:
    /// `(Δ_ij G_ij ± conj(Δ_ji) G_ji)/2 = G_ij (Δ_ij ∓ conj(Δ_ji))/2`.
    fn transposed(self) -> Self {
        Self {
            part: if self.antisymmetric() {
                self.part.swapped()
            } else {
                self.part
            },
            check: Check::None,
            ..self
        }
    }

    /// The op of `C(S(X)) ∘ g⁽ᵏ⁺¹⁾` written on `C(X)`, with `C(Y) = YΛ ∓ ΛY`
    /// (`−` for `Diff`, `+` for `Sum`, `Λ` real diagonal): `C` maps the
    /// Hermitian part to the anti-Hermitian one and back under `−`
    /// (`C(Y†) = −C(Y)†`), and keeps each under `+` (`C(Y†) = C(Y)†`), so
    /// `C(S(X)) = S̃(C(X))` with `S̃` exchanged for `Diff` only.
    fn next(self) -> Result<Self, SemanticAdError> {
        Ok(Self {
            order: self
                .order
                .checked_add(1)
                .ok_or_else(|| rule_error("the derivative order exceeds 255"))?,
            part: if self.kernel == Kernel::Diff {
                self.part.swapped()
            } else {
                self.part
            },
            check: Check::None,
            ..self
        })
    }

    /// The sign of `ΛY` in `C(Y) = YΛ ∓ ΛY`: `δφ_ij = δλ_j ∓ δλ_i` for
    /// `φ_ij = λ_j ∓ λ_i`.
    fn sign(self) -> Complex64 {
        match self.kernel {
            Kernel::Sum => Complex64::ONE,
            _ => -Complex64::ONE,
        }
    }

    /// `G_ij` for the spectrum `values`.
    fn factor(self, values: &[f64], (i, j): (usize, usize), tol: FactorizationAdTol) -> f64 {
        match self.kernel {
            Kernel::DiagRe => f64::from(u8::from(i == j)),
            Kernel::Diff if i == j => 0.0,
            Kernel::Diff => {
                let epsilon = match tol.policy {
                    DegeneracyPolicy::Strict => None,
                    DegeneracyPolicy::Broadened { epsilon } => Some(epsilon),
                };
                inverse_derivative(values[j] - values[i], self.order, epsilon, tol)
            }
            Kernel::Sum => inverse_derivative(values[i] + values[j], self.order, None, tol),
        }
    }
}

/// `g⁽ᵏ⁾(x)` for `g = inv_safe(·, degeneracy_atol)` (`epsilon` absent) or
/// `g(x) = x/(x² + ε)`: `(−1)ᵏ k!/xᵏ⁺¹` above the cut and zero below it,
/// or `Re[(−1)ᵏ k!/(x + i√ε)ᵏ⁺¹]`, since `x/(x² + ε) = Re 1/(x + i√ε)` and
/// differentiation in real `x` commutes with `Re`. Order zero is the
/// first-order pullback's own factor.
fn inverse_derivative(x: f64, order: u8, epsilon: Option<f64>, tol: FactorizationAdTol) -> f64 {
    if order == 0 {
        return match epsilon {
            None => inv_safe(x, tol.degeneracy_atol),
            Some(_) => inverse_gap(x, 0.0, tol).0,
        };
    }
    let k = i32::from(order);
    let signed_factorial = (1..=k).fold(1.0, |product, n| -product * f64::from(n));
    match epsilon {
        None if x.abs() < tol.degeneracy_atol => 0.0,
        None => signed_factorial / x.powi(k + 1),
        Some(epsilon) => signed_factorial * Complex64::new(x, epsilon.sqrt()).powi(-(k + 1)).re,
    }
}

/// `S(X) ∘ G(D)` on every coupled sector of an endomorphism payload (one
/// input `X` for [`Kernel::DiagRe`], `X` and `D` otherwise), for the
/// factorization `operation` under `tol`.
#[derive(Clone, Debug)]
pub(super) struct SpectralScaleOp {
    regions: Arc<[symtn_core::CoupledSectorRegion]>,
    /// `compose` on the bond, which the rules emit toward `D`.
    compose: ContractOp,
    spec: Spectral,
    operation: &'static str,
    tol: FactorizationAdTol,
}

impl SpectralScaleOp {
    /// The op with `spec` and this op's bond, operation and tolerances.
    fn with(&self, spec: Spectral) -> Self {
        Self {
            spec,
            ..self.clone()
        }
    }
}

/// Records `spec` of `x` (and the spectrum `d`, absent for
/// [`Kernel::DiagRe`]) on `x`'s space, an endomorphism shared by `d`.
pub(super) fn spectral_scale<R, D>(
    engines: &mut Engines<'_>,
    x: &TensorMap<R, D, Tracked>,
    d: Option<&TensorMap<R, D, Tracked>>,
    spec: Spectral,
    operation: &'static str,
    tol: FactorizationAdTol,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let space = x.logical_space();
    let homspace = space.space().homspace();
    if homspace.codomain() != homspace.domain()
        || spec.reads_spectrum() != d.is_some()
        || d.is_some_and(|d| d.logical_space().space() != space.space())
    {
        return Err(Error::Internal(
            "a spectral scale reads an endomorphism and, unless it is diag(Re ·), its spectrum \
             on the same space",
        ));
    }
    if spec.kernel == Kernel::DiagRe && spec.part != Part::All {
        return Err(Error::Internal("diag(Re ·) takes all of its input"));
    }
    if spec.check != Check::None && (spec.kernel != Kernel::Diff || spec.order != 0) {
        return Err(Error::Internal(
            "only the first-order gap factor checks its pairs",
        ));
    }
    let op = SpectralScaleOp {
        regions: regions(space)?,
        compose: ContractOp::compose_on::<R, D>(&x.runtime, space),
        spec: Spectral {
            order: if spec.reads_spectrum() { spec.order } else { 0 },
            ..spec
        },
        operation,
        tol,
    };
    let mut inputs = vec![payload(x)?];
    if let Some(d) = d {
        inputs.push(payload(d)?);
    }
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(x.published(space.clone(), Tracked { value }))
}

impl SymtnOp for SpectralScaleOp {
    const FAMILY: &'static str = SPECTRAL_SCALE_FAMILY;

    fn arity(&self) -> usize {
        1 + usize::from(self.spec.reads_spectrum())
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        SymtnOp::key(&self.compose, hasher);
        std::hash::Hash::hash(&self.spec, &mut HasherRef(hasher));
        hasher.write(self.operation.as_bytes());
        hash_tol(hasher, self.tol);
    }

    fn same(&self, other: &Self) -> bool {
        self.compose.same(&other.compose)
            && self.spec == other.spec
            && self.operation == other.operation
            && self.tol == other.tol
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        same_as_input(ctx)
    }
}

extension_op!(SpectralScaleOp);

/// The executor of [`SpectralScaleOp`]: one pass over every sector's block,
/// judging or cautioning its pairs when the op checks them.
pub(super) fn execute_spectral_scale(
    op: &SpectralScaleOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let fail = failure(SPECTRAL_SCALE_FAMILY);
    let (x, d) = match inputs {
        [x] if op.arity() == 1 => (x, None),
        [x, d] if op.arity() == 2 => (x, Some(d)),
        _ => {
            return Err(tenferro_tensor::Error::invalid_argument(
                SPECTRAL_SCALE_FAMILY,
                "inputs",
                "the block, and the spectrum unless the kernel is diag(Re ·)",
            ))
        }
    };
    // A refusal or caution belongs to the session whose derivative call
    // runs; outside one it would be lost, so a checked op does not run.
    let log = match op.spec.check {
        Check::None => None,
        Check::Cotangent | Check::Tangent => Some(active_log().ok_or_else(|| {
            fail(&"a checked spectral scale runs only inside AdSession::grad, vjp or jvp")
        })?),
    };
    with_dtype!(x.dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let x = x.as_slice::<D>()?;
        let d = d.map(|d| d.as_slice::<D>()).transpose()?;
        let mut out = vec![<D as FactorScalar>::from_complex64(Complex64::ZERO); x.len()];
        // One spectrum buffer for every sector: `Finding` reads it by index.
        let mut values = Vec::new();
        for region in op.regions.iter() {
            let (range, k) = (region.range(), region.rows());
            let block = &x[range.clone()];
            values.clear();
            if let Some(d) = d {
                values.extend(diagonal_entries(d, region).map(|value| value.widen_complex().re));
            }
            let mut finding = match op.spec.check {
                Check::Tangent => Finding::of_tangent(),
                _ => Finding::new(),
            };
            for j in 0..k {
                for i in 0..k {
                    let z = op.spec.part.of(block, k, (i, j));
                    let value = match (op.spec.kernel, op.spec.check) {
                        (Kernel::DiagRe, _) if i == j => Complex64::new(z.re, 0.0),
                        (Kernel::DiagRe, _) => Complex64::ZERO,
                        (_, Check::None) => z * op.spec.factor(&values, (i, j), op.tol),
                        _ => z * finding.inverse_gap(&values, (i, j), z, op.tol),
                    };
                    out[range.start + i + j * k] = <D as FactorScalar>::from_complex64(value);
                }
            }
            match (&log, op.spec.check) {
                (Some(log), Check::Cotangent) => {
                    finding.judge(
                        SPECTRAL_SCALE_FAMILY,
                        op.operation,
                        region.coupled(),
                        op.tol,
                        log,
                    )?;
                }
                (Some(log), Check::Tangent) => {
                    finding.caution(op.operation, region.coupled(), op.tol, log);
                }
                _ => {}
            }
        }
        payload_output(out)
    })
}

/// A typed failure while this family's rules build their ops.
fn rule_error(message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: SPECTRAL_SCALE_FAMILY,
        role: SemanticAdRuleRole::Linearize,
        message: message.into(),
    }
}

/// The rules of [`SpectralScaleOp`], each emitting only this family,
/// `compose` and `combine`. With `Z = S(X)`, `G' = g⁽ᵏ⁺¹⁾(φ)`, `φ_ij = λ_j ∓
/// λ_i` and `δΛ = diag(Re δD)` (the op reads only `D`'s real diagonal):
///
/// - tangent: `S(δX) ∘ G + (Z δΛ ∓ δΛ Z) ∘ G'`, the second term written as
///   the next-order op of `C(X) = X δΛ ∓ δΛ X` ([`Spectral::next`]);
/// - transpose toward `X`: the same op on `Δ` ([`Spectral::transposed`]);
/// - transpose toward `D`: with `Y = Δ ∘ G'` (and its part) and `Re⟨Y, X δΛ⟩
///   = Re⟨X† Y, δΛ⟩`, `Re⟨Y, δΛ X⟩ = Re⟨Y X†, δΛ⟩`, it is `diag(Re(X† Y ∓
///   Y X†))`: MatrixAlgebraKit has no second-order rule to follow, so this
///   is the transpose of the tangent above, read backwards.
///
/// `diag(Re ·)` is linear and self-adjoint, its own transpose.
#[derive(Debug)]
pub(super) struct SpectralScaleRule;

impl SpectralScaleRule {
    /// Emits `C(X) = X δΛ ∓ δΛ X` (`[a, b] = [X, δΛ]`) or its transpose
    /// `X† Y ∓ Y X†` toward `δΛ` (`[a, b] = [X, Y]`).
    fn commutator(
        op: &SpectralScaleOp,
        builder: &mut SemanticProgramBuilder,
        [a, b]: [ProgramValue; 2],
        transpose: bool,
    ) -> Result<ProgramValue, SemanticAdError> {
        let (first, second) = if transpose {
            (
                op.compose.transpose(1, builder, b, a)?,
                op.compose.transpose(0, builder, b, a)?,
            )
        } else {
            (
                emit(builder, op.compose.clone(), &[a, b])?,
                emit(builder, op.compose.clone(), &[b, a])?,
            )
        };
        let combine = CombineOp {
            alpha: Complex64::ONE,
            beta: Some(op.spec.sign()),
        };
        emit(builder, combine, &[first, second])
    }
}

impl SemanticLinearizeRule for SpectralScaleRule {
    fn family_id(&self) -> &'static str {
        SPECTRAL_SCALE_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<SpectralScaleOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let primal = request.primal_inputs();
        let mut terms = Vec::new();
        if let AdValue::Value(dx) = request.tangent_inputs()[0] {
            let mut inputs = vec![dx];
            inputs.extend(primal.get(1).copied());
            let linear = Spectral {
                check: Check::None,
                ..op.spec
            };
            terms.push(emit(builder, op.with(linear), &inputs)?);
        }
        if let Some(&AdValue::Value(dd)) = request.tangent_inputs().get(1) {
            let lambda = emit(builder, op.with(Spectral::diag_re()), &[dd])?;
            let c = Self::commutator(op, builder, [primal[0], lambda], false)?;
            terms.push(emit(builder, op.with(op.spec.next()?), &[c, primal[1]])?);
        }
        Ok(SemanticLinearizeResult::new([sum(builder, terms)?], []))
    }
}

impl SemanticLinearTransposeRule for SpectralScaleRule {
    fn family_id(&self) -> &'static str {
        SPECTRAL_SCALE_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op =
            rule_payload::<SpectralScaleOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let mut result = vec![AdValue::Absent; op.arity()];
        let AdValue::Value(delta) = request.cotangent_outputs()[0] else {
            return Ok(result.into_boxed_slice());
        };
        let d = if op.spec.reads_spectrum() {
            Some(request.primal_input_value(1)?)
        } else {
            None
        };
        if request.active_inputs()[0] {
            let mut inputs = vec![delta];
            inputs.extend(d);
            result[0] = AdValue::Value(emit(builder, op.with(op.spec.transposed()), &inputs)?);
        }
        if let (Some(d), Some(true)) = (d, request.active_inputs().get(1).copied()) {
            let x = request.primal_input_value(0)?;
            let y = emit(builder, op.with(op.spec.next()?.transposed()), &[delta, d])?;
            let c = Self::commutator(op, builder, [x, y], true)?;
            result[1] = AdValue::Value(emit(builder, op.with(Spectral::diag_re()), &[c])?);
        }
        Ok(result.into_boxed_slice())
    }
}
