//! `SpectralScaleOp`: per coupled sector, `S(X) ∘ G`, the elementwise
//! product of a part `S(X)` of a block (all of it, its Hermitian or its
//! anti-Hermitian part, or its adjoint) with a matrix `G` of spectral
//! functions of the tracked spectrum `D`, the real diagonal of a dense
//! payload on a bond. It is the factor a factorization's derivative rules multiply by:
//! MatrixAlgebraKit's `inv_safe` gap factor `F_ij = 1/(λ_j − λ_i)`
//! (MatrixAlgebraKit 0.6.12
//! `src/pullbacks/eigh.jl:31`, `src/pushforwards/eigh.jl:13`) and sum factor
//! `1/(σ_i + σ_j)` (`src/pullbacks/svd.jl:85`, `src/pushforwards/svd.jl:
//! 29`), the column factor `1/s_j` of the phase-gauge correction
//! (`src/pushforwards/eigh.jl:17`), the inverse singular values of the SVD's
//! complement terms and its rank masks (`src/pushforwards/svd.jl:12-56`)
//! and pullback (`src/pullbacks/svd.jl:93, 172-179`), their derivatives,
//! and the real diagonal `diag(Re X)` (`src/pushforwards/eigh.jl:10`).
//!
//! It is also the tracked power `s^p` of a diagonal factor
//! ([`TensorMap::diagonal_pow`]), the one term with no block: `G(D)` itself,
//! `X = 1` ([`Kernel::DiagPow`]).
//!
//! `X` is a block on the bond itself, or, for the column and row factors, a
//! block whose columns (rows) are the bond's: the SVD's `U` (`Vᴴ`). One op
//! may also sum several such factors over several blocks of the bond
//! ([`Term`]), each weighting its blocks, in one pass per sector.
//!
//! The family is closed under differentiation: `G` is recomputed from the
//! tracked `D` by the executor, never stored, and the op's rules emit only
//! itself (one order higher toward `D`), `compose` and `combine`, which have
//! rules of their own. So a derivative through it differentiates again.
//!
//! Every block keeps its coupled sector, so TensorKit's `dim(c)` weights
//! are equal on the input and output sides and cancel: each rule below is
//! derived blockwise in the metric `Re tr(A† B)`.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::contract::ContractOp;
use super::factor::{
    check_payload, checked_log, hash_tol, judge, read_spectrum, regions, session_tol, ByCoupled,
    Finding,
};
use super::*;
use crate::typed::factorize::power_derivative;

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
    /// `g⁽ᵏ⁾(λ_j)`, `g(x) = 1/x` exactly and zero at `x = 0` only: the
    /// column factor `1/s_j` of the phase-gauge correction, which
    /// MatrixAlgebraKit divides by without a cut (`src/pushforwards/
    /// eigh.jl:17`). Why no tolerance: `s_j` is a dimensionless entry of a
    /// unit vector, at least `1/√rows`, and `degeneracy_atol` is in
    /// eigenvalue units, so cutting at it would zero the correction
    /// silently for a large spectrum; `s_j = 0` only for a zero column,
    /// whose gathered entry is zero too. It takes all of `X`
    /// ([`Part::All`]): `X ↦ X δΛ` keeps no Hermitian part, so a part of `X`
    /// would not be closed under its derivative toward `D`.
    Col,
    /// `λ_j` itself (its derivative `1` at order 1, `0` beyond), on a block
    /// whose columns are the bond's: the column scaling `U diag(φ)` of the
    /// SVD's phase correction, elementwise as MatrixAlgebraKit's `U₁ .*
    /// infinitesimal_phases` (`src/pushforwards/svd.jl:65`). All of `X`.
    ColValue,
    /// `g⁽ᵏ⁾(σ_j)`, `g = inv_safe(·, rank_atol)`, on a block whose columns
    /// are the bond's (`U`'s) and that has more rows: `1/σ_j` inside the
    /// rank and zero past it, MatrixAlgebraKit's `ΔAV₁ ./ transpose(S₁)`
    /// (`src/pushforwards/svd.jl:34-37`). Zero on a block with exactly the
    /// bond's rows, MatrixAlgebraKit's `if m > r` read structurally: there
    /// `1 − UUᴴ` vanishes, so the term it scales is rounding alone. All of
    /// `X`, as [`Self::Col`].
    RankCol,
    /// `g⁽ᵏ⁾(σ_i)`, likewise on a block whose rows are the bond's (`Vᴴ`'s)
    /// and that has more columns: `S₁ .\ UᴴΔA₁` (`src/pushforwards/svd.jl:
    /// 50-53`), zero on a block with exactly the bond's columns.
    RankRow,
    /// [`Self::RankCol`] on every block whose columns are the bond's, a
    /// square one included: `ΔU₊ ./ S₀ᵀ` of the SVD's pullback
    /// (`src/pullbacks/svd.jl:172-175`). Why not silent on a square block:
    /// the pullback folds the complement projection `−U (UᴴΔU) S⁺` into its
    /// middle factor, so `ΔU S⁺` is formed whatever the shape, and silencing
    /// it would leave that fold uncancelled.
    InvCol,
    /// [`Self::RankRow`] on every block whose rows are the bond's: `S₀ .\
    /// ΔV₊ᴴ` (`svd.jl:176-179`), for the reason of [`Self::InvCol`].
    InvRow,
    /// `[σ_i ≥ rank_atol][σ_j ≥ rank_atol]`: the block inside the rank,
    /// MatrixAlgebraKit's `U₁ᴴΔAV₁` (`src/pushforwards/svd.jl:12-21`) on
    /// the descending spectrum `svd_rank` counts. Piecewise constant in `D`,
    /// so its derivative toward `D` is zero, as is every order of
    /// `inv_safe`'s cut.
    BelowRank,
    /// `[σ_i ≥ rank_atol][σ_j < rank_atol] g⁽ᵏ⁾(σ_i)`, `g = 1/x`: rows
    /// inside the rank scaled by `1/σ_i`, columns past it. On `K = UᴴδA V`
    /// it is MatrixAlgebraKit's `V₂ᴴΔV₁` adjointed (`src/pushforwards/
    /// svd.jl:53-58`) and the part of `S₁ .\ UᴴΔA₁` along `V₂`. The mask is
    /// constant in `D`, the factor varies with `σ_i` as [`Self::RankRow`].
    FromRank,
    /// `[σ_i < rank_atol][σ_j ≥ rank_atol] g⁽ᵏ⁾(σ_j)`: rows past the rank,
    /// columns inside it scaled by `1/σ_j`, the transposed block: on `K` it
    /// is `U₂ᴴΔU₁` (`svd.jl:38-43`) and the part of `ΔAV₁ ./ transpose(S₁)`
    /// along `U₂`.
    ToRank,
    /// `δ_ij`, and the real part taken: `diag(Re X)`. It reads no
    /// spectrum, has no order and takes all of `X` ([`Part::All`]).
    DiagRe,
    /// `δ_ij [σ_i ≥ rank_atol]`, the real part taken: `diag(Re X)` inside
    /// the rank, MatrixAlgebraKit's `real.(diagview(ΔS))[J₁]`
    /// (`src/pullbacks/svd.jl:93`). Piecewise constant in `D`, as
    /// [`Self::BelowRank`]. All of `X`.
    RankDiagRe,
    /// `δ_ij g⁽ᵏ⁾(λ_i)`, the real part taken, `g(x) = x^p`:
    /// `p(p−1)…(p−k+1) x^(p−k)`, zero where that falling factorial is,
    /// and zero where `p − k < 0` and `|x| < rank_atol` (the power of
    /// `inv_safe(x, rank_atol)`): the elementwise rule of TensorKit 0.17.5's
    /// `pinv(d; atol = rank_atol)`, `abs(x) < tol ? zero(x) : pinv(x)`
    /// (`src/tensors/diagonal.jl:376`), whose `atol > 0` sets `rtol = 0` and
    /// so `tol = rank_atol` (`:371-375`). At order 0 with no block it is
    /// `x^p` itself, TensorKit's elementwise `sqrt(d)` and `inv(d)` of a
    /// `DiagonalTensorMap` (`diagonal.jl:362, 391-397`). All of `X`.
    DiagPow(Power),
}

impl Kernel {
    /// The kernel of `Gᵀ`, for the two that take the adjoint of a block
    /// ([`admitted`]): the blocks across the rank exchange. Every other
    /// kernel is returned as it is.
    fn transposed(self) -> Self {
        match self {
            Self::FromRank => Self::ToRank,
            Self::ToRank => Self::FromRank,
            kernel => kernel,
        }
    }
}

/// An exponent by its bits, so that [`Kernel`] stays `Eq` and `Hash`;
/// `−0.0` is stored as `0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Power(u64);

impl Power {
    fn new(p: f64) -> Self {
        Self((p + 0.0).to_bits())
    }

    fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// Which indices of `X`'s block the bond runs along.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Along {
    /// Both: `X` is an endomorphism of the bond.
    Both,
    Cols,
    Rows,
}

/// The part of `X` the kernel multiplies, taken in the same pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Part {
    All,
    /// `(X + X†)/2`.
    Hermitian,
    /// `(X − X†)/2`.
    AntiHermitian,
    /// `X†`.
    Adjoint,
}

impl Part {
    /// Column `j` of `S(x)` into `line`, `x` column-major with `line.len()`
    /// rows (square unless the part is all of it).
    fn gather<D: TensorScalar>(self, x: &[D], j: usize, line: &mut [D]) {
        let rows = line.len();
        let column = &x[j * rows..][..rows];
        match self {
            Self::All => line.copy_from_slice(column),
            Self::Adjoint => {
                for (i, slot) in line.iter_mut().enumerate() {
                    *slot = FactorScalar::adjoint(x[j + i * rows]);
                }
            }
            Self::Hermitian | Self::AntiHermitian => {
                let sign = if self == Self::Hermitian { 0.5 } else { -0.5 };
                for (i, (slot, &value)) in line.iter_mut().zip(column).enumerate() {
                    *slot = value.scale_by_coefficient(0.5)
                        + FactorScalar::adjoint(x[j + i * rows]).scale_by_coefficient(sign);
                }
            }
        }
    }

    /// The Hermitian and anti-Hermitian parts exchanged.
    fn swapped(self) -> Self {
        match self {
            Self::All => Self::All,
            Self::Hermitian => Self::AntiHermitian,
            Self::AntiHermitian => Self::Hermitian,
            Self::Adjoint => Self::Adjoint,
        }
    }
}

/// What the executor checks on the data, decided statically by the rule
/// that emits the op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Check {
    /// Nothing: every instance a rule of this family emits, but the
    /// first-order [`Kernel::DiagPow`] of the primal power's rules. Its
    /// pairs are those of the first-order instance in the same program,
    /// which judged them.
    None,
    /// `X` is a cotangent's gauge-dependent part: [`Finding::judge`], so
    /// `Strict` refuses and `Broadened` cautions. On the gap factor, `S(X)`'s
    /// degenerate pairs; on [`Kernel::InvCol`] ([`Kernel::InvRow`]), the
    /// entries in a column (row) past the rank; on [`Kernel::RankDiagRe`],
    /// the complex modulus of the diagonal past it; on
    /// [`Kernel::DiagPow`], `|Re X_ii|` where the power is cut.
    Cotangent,
    /// `X` is a tangent: [`Finding::caution`] under either policy, never a
    /// refusal, with the diagonal left out of the gauge residual
    /// ([`Finding::of_tangent`]): `K_ii` is the value's tangent. On the gap
    /// factor, `S(X)`'s degenerate pairs; on [`Kernel::BelowRank`], the SVD
    /// tangent `K = U†δA V`: the degenerate pairs of its Hermitian part
    /// inside the rank (the part MatrixAlgebraKit divides by the gap,
    /// `src/pushforwards/svd.jl:28`), and every entry in a row or column
    /// past the rank. The singular vectors past the rank of a
    /// rank-deficient sector are a gauge, so those entries depend on the
    /// basis the decomposition chose there: the pushforward reads the
    /// mixed blocks through the complement and gauge terms and drops only
    /// the block past the rank on both sides, `K₂₂`. On [`Kernel::DiagPow`],
    /// `|Re X_ii|` where the power is cut.
    Tangent,
}

/// The semantic parameters of a [`SpectralScaleOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Spectral {
    pub(super) kernel: Kernel,
    pub(super) order: u8,
    pub(super) part: Part,
    pub(super) check: Check,
    /// `G` times the rank mask `[σ_i ≥ rank_atol][σ_j ≥ rank_atol]`: the
    /// kernel of a block masked to the rank, as the SVD pullback restricts
    /// its middle factor to `1:r` (MatrixAlgebraKit `src/pullbacks/svd.jl:
    /// 84-85`). The mask is piecewise constant in `D`, so every derivative
    /// keeps it; a checked gap factor judges only the pairs inside it
    /// ([`Caution::smallest_gap`] is among the values at or above the rank
    /// cutoff). Only on the bond itself.
    pub(super) ranked: bool,
}

impl Spectral {
    /// The block `X` itself, times `G` of `kernel` at order 0, unchecked.
    pub(super) fn plain(kernel: Kernel) -> Self {
        Self {
            kernel,
            order: 0,
            part: Part::All,
            check: Check::None,
            ranked: false,
        }
    }

    /// Whether `D` is an input.
    fn reads_spectrum(self) -> bool {
        self.kernel != Kernel::DiagRe
    }

    /// Whether `G` changes with `D`: not for `diag(Re ·)` and the rank
    /// masks.
    fn varies(self) -> bool {
        !matches!(
            self.kernel,
            Kernel::DiagRe | Kernel::BelowRank | Kernel::RankDiagRe
        )
    }

    fn along(self) -> Along {
        match self.kernel {
            Kernel::Col | Kernel::ColValue | Kernel::RankCol | Kernel::InvCol => Along::Cols,
            Kernel::RankRow | Kernel::InvRow => Along::Rows,
            _ => Along::Both,
        }
    }

    /// `diag(Re ·)`, unchecked.
    pub(super) fn diag_re() -> Self {
        Self::plain(Kernel::DiagRe)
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
    /// `(Δ_ij G_ij ± conj(Δ_ji) G_ji)/2 = G_ij (Δ_ij ∓ conj(Δ_ji))/2`. For
    /// the adjoint part, `(Δ ∘ G)† = Δ† ∘ Gᵀ`: the part stays and the kernel
    /// is transposed.
    fn transposed(self) -> Self {
        Self {
            kernel: if self.part == Part::Adjoint {
                self.kernel.transposed()
            } else {
                self.kernel
            },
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
    /// `C(S(X)) = S̃(C(X))` with `S̃` exchanged for `Diff` only. For the
    /// column and row kernels, `C(Y) = YΛ` or `ΛY` and `S` is all of `X`.
    fn next(self, role: SemanticAdRuleRole) -> Result<Self, SemanticAdError> {
        Ok(Self {
            order: self.order.checked_add(1).ok_or_else(|| {
                invariant(
                    SPECTRAL_SCALE_FAMILY,
                    role,
                    "the derivative order exceeds 255",
                )
            })?,
            part: if self.kernel == Kernel::Diff {
                self.part.swapped()
            } else {
                self.part
            },
            check: Check::None,
            ..self
        })
    }

    /// The coefficients of `YΛ` and `ΛY` in `C(Y)`: `δφ_ij = δλ_j ∓ δλ_i`
    /// for `φ_ij = λ_j ∓ λ_i`, `δλ_j` for the column kernels (`φ_ij =
    /// λ_j`), `δλ_i` for the row kernels, zero for a `G` constant in `D`.
    /// They exchange for the adjoint part, `a X†Λ + b ΛX† = (b XΛ + a ΛX)†`.
    fn sides(self) -> [f64; 2] {
        let [a, b] = match self.kernel {
            Kernel::Diff => [1.0, -1.0],
            Kernel::Sum => [1.0, 1.0],
            Kernel::Col | Kernel::ColValue | Kernel::RankCol | Kernel::InvCol | Kernel::ToRank => {
                [1.0, 0.0]
            }
            Kernel::RankRow | Kernel::InvRow | Kernel::FromRank => [0.0, 1.0],
            // `(X δΛ)_ii = X_ii δλ_i`.
            Kernel::DiagPow(_) => [1.0, 0.0],
            Kernel::DiagRe | Kernel::BelowRank | Kernel::RankDiagRe => [0.0, 0.0],
        };
        if self.part == Part::Adjoint {
            [b, a]
        } else {
            [a, b]
        }
    }

    /// Whether `G_ij` is a function of the pair, `g(σ_j ∓ σ_i)`, rather than
    /// a product `r_i c_j` of a row's and a column's factor.
    fn pairs(self) -> bool {
        matches!(self.kernel, Kernel::Diff | Kernel::Sum)
    }

    /// The factor `r_l` of row `l` (`Along::Rows`) or `c_l` of column `l`
    /// (`Along::Cols`) of `G_ij = r_i c_j` for the spectrum `values`, the
    /// rank mask included. A pair kernel's `r` and `c` are its mask alone,
    /// its `g` is [`Self::fill_pairs`]'.
    fn line(self, values: &[f64], along: Along, l: usize, tol: FactorizationAdTol) -> f64 {
        let inside = |l: usize| !past_rank(values[l], tol);
        let rank = |l: usize| inverse_derivative(values[l], self.order, None, tol.rank_atol);
        let mask = |inside: bool| f64::from(u8::from(inside));
        if self.ranked && !inside(l) {
            return 0.0;
        }
        let row = along == Along::Rows;
        match (self.kernel, row) {
            (Kernel::Diff | Kernel::Sum | Kernel::DiagRe, _)
            | (Kernel::Col | Kernel::ColValue | Kernel::RankCol | Kernel::InvCol, true)
            | (Kernel::RankRow | Kernel::InvRow, false) => 1.0,
            (Kernel::Col, false) => inverse_derivative(values[l], self.order, None, 0.0),
            (Kernel::ColValue, false) => match self.order {
                0 => values[l],
                1 => 1.0,
                _ => 0.0,
            },
            (Kernel::RankCol | Kernel::InvCol, false)
            | (Kernel::RankRow | Kernel::InvRow, true) => rank(l),
            (Kernel::BelowRank | Kernel::RankDiagRe, _) => mask(inside(l)),
            (Kernel::FromRank, true) | (Kernel::ToRank, false) => {
                if inside(l) {
                    rank(l)
                } else {
                    0.0
                }
            }
            (Kernel::FromRank, false) | (Kernel::ToRank, true) => mask(!inside(l)),
            // Read entry by entry ([`Self::diagonal`]), never as a line.
            (Kernel::DiagPow(_), _) => 0.0,
        }
    }

    /// The factor of diagonal entry `i` of a diagonal kernel for the
    /// spectrum `values`, `None` where the kernel drops the entry: past the
    /// rank ([`Kernel::RankDiagRe`]) or a cut power ([`Kernel::DiagPow`]).
    fn diagonal(self, values: &[f64], i: usize, tol: FactorizationAdTol) -> Option<f64> {
        match self.kernel {
            Kernel::RankDiagRe => (!past_rank(values[i], tol)).then_some(1.0),
            Kernel::DiagPow(p) => power_derivative(values[i], p.get(), self.order, tol.rank_atol),
            _ => Some(1.0),
        }
    }

    /// `g⁽ᵏ⁾(σ_j − σ_i)` (`Diff`, zero at `i = j`) or `g⁽ᵏ⁾(σ_i + σ_j)`
    /// (`Sum`) for every row `i` of column `j`, into `line`. Why one loop per
    /// order and policy: with them constant the loop is a division and a
    /// select, which vectorizes.
    fn fill_pairs(self, values: &[f64], j: usize, tol: FactorizationAdTol, line: &mut [f64]) {
        fn fill(line: &mut [f64], values: &[f64], sigma: f64, sign: f64, g: impl Fn(f64) -> f64) {
            for (slot, &value) in line.iter_mut().zip(values) {
                *slot = g(sigma + sign * value);
            }
        }
        let (sign, epsilon) = match (self.kernel, tol.policy) {
            (Kernel::Diff, DegeneracyPolicy::Broadened { epsilon }) => (-1.0, Some(epsilon)),
            (Kernel::Diff, DegeneracyPolicy::Strict) => (-1.0, None),
            _ => (1.0, None),
        };
        let (sigma, atol, order) = (values[j], tol.degeneracy_atol, self.order);
        match (order, epsilon) {
            (0, None) => fill(line, values, sigma, sign, |x| {
                inverse_derivative(x, 0, None, atol)
            }),
            (0, Some(e)) => fill(line, values, sigma, sign, |x| {
                inverse_derivative(x, 0, Some(e), atol)
            }),
            _ => fill(line, values, sigma, sign, |x| {
                inverse_derivative(x, order, epsilon, atol)
            }),
        }
        if self.kernel == Kernel::Diff {
            if let Some(slot) = line.get_mut(j) {
                *slot = 0.0;
            }
        }
    }
}

/// Whether `value` of a spectrum is past the rank.
fn past_rank(value: f64, tol: FactorizationAdTol) -> bool {
    value < tol.rank_atol
}

/// `g⁽ᵏ⁾(x)` for `g = inv_safe(·, atol)` (`epsilon` absent; MatrixAlgebraKit
/// `src/common/safemethods.jl:20`) or `g(x) = x/(x² + ε)`: `(−1)ᵏ k!/xᵏ⁺¹`
/// above the cut and zero below it (and at `x = 0` when the cut is zero),
/// or `Re[(−1)ᵏ k!/(x + i√ε)ᵏ⁺¹]`, since `x/(x² + ε) = Re 1/(x + i√ε)` and
/// differentiation in real `x` commutes with `Re`. Order zero is the
/// first-order pullback's own factor.
#[inline]
fn inverse_derivative(x: f64, order: u8, epsilon: Option<f64>, atol: f64) -> f64 {
    let k = i32::from(order);
    let signed_factorial = || (1..=k).fold(1.0, |product, n| -product * f64::from(n));
    match (order, epsilon) {
        (_, None) if x.abs() < atol || x == 0.0 => 0.0,
        (0, None) => x.recip(),
        (0, Some(epsilon)) => x / (x * x + epsilon),
        (_, None) => signed_factorial() / x.powi(k + 1),
        (_, Some(epsilon)) => {
            signed_factorial() * Complex64::new(x, epsilon.sqrt()).powi(-(k + 1)).re
        }
    }
}

/// One coupled sector: `X`'s block (`rows × cols` from `start`) and the
/// spectrum's (`k × k` from `bond`).
#[derive(Clone, Copy, Debug)]
struct Block {
    coupled: crate::sector::SectorId,
    start: usize,
    rows: usize,
    cols: usize,
    bond: usize,
    k: usize,
}

/// The payloads of one space an op reads as `X`: its blocks, and the
/// products `X·Λ` and `Λ·X` with a payload on the bond (where defined),
/// which the rules emit toward `D`.
#[derive(Clone, Debug)]
struct Side {
    blocks: Arc<[Block]>,
    products: [Option<ContractOp>; 2],
}

impl Side {
    fn new<R, D>(
        space: &BoundDynamicFusionMapSpace<R>,
        bond: &BoundDynamicFusionMapSpace<R>,
        along: Along,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        if along == Along::Both && space.space() != bond.space() {
            return Err(Error::Internal(
                "a spectral scale of this kernel reads a block on the bond",
            ));
        }
        let bond_regions = regions(bond)?;
        let bond_regions = ByCoupled::new(&bond_regions);
        let blocks = regions(space)?
            .iter()
            .map(|region| {
                let partner = bond_regions
                    .get(region.coupled())
                    .filter(|b| match along {
                        Along::Cols => b.rows() == region.cols(),
                        _ => b.rows() == region.rows(),
                    })
                    .ok_or(Error::Internal(
                        "every block of a spectral scale runs along a bond sector",
                    ))?;
                Ok(Block {
                    coupled: region.coupled(),
                    start: region.range().start,
                    rows: region.rows(),
                    cols: region.cols(),
                    bond: partner.range().start,
                    k: partner.rows(),
                })
            })
            .collect::<Result<Arc<[Block]>, Error>>()?;
        let product = |operands: [&BoundDynamicFusionMapSpace<R>; 2]| {
            ContractOp::compose::<R, D>(operands.map(|space| (space, false)), space)
        };
        Ok(Self {
            blocks,
            products: [
                (along != Along::Rows).then(|| product([space, bond])),
                (along != Along::Cols).then(|| product([bond, space])),
            ],
        })
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        for product in &self.products {
            hasher.write_u8(u8::from(product.is_some()));
            if let Some(product) = product {
                SymtnOp::key(product, hasher);
            }
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.products
            .iter()
            .zip(&other.products)
            .all(|pair| match pair {
                (Some(lhs), Some(rhs)) => lhs.same(rhs),
                (None, None) => true,
                _ => false,
            })
    }
}

/// One term of a [`SpectralScaleOp`]: `spec` of `Σ c·X_i` over its
/// operands `(i, c)`, the blocks `X_i` weighted by real coefficients `c`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Term {
    pub(super) spec: Spectral,
    pub(super) operands: Vec<(usize, f64)>,
}

/// `Σ_t spec_t(Σ c X_i) ∘ G_t(D)` on every coupled sector of the blocks `X_i`
/// (one input `X` for [`Kernel::DiagRe`], the blocks and `D` otherwise),
/// for the factorization `operation` under `tol`. One term on one block is
/// `S(X) ∘ G(D)`; several, all on the bond, run in one pass over each
/// sector, as the middle factors of the SVD's rules do.
#[derive(Clone, Debug)]
pub(super) struct SpectralScaleOp {
    x: Side,
    /// The bond, `D`'s space: where `diag(Re ·)` of `δD` and of the
    /// transpose toward `D` run.
    bond: Side,
    terms: Arc<[Term]>,
    /// The number of blocks `X_i`, the first inputs.
    inputs: usize,
    operation: &'static str,
    tol: FactorizationAdTol,
    /// The bond positions whose gauge the SVD tangent's check judges
    /// ([`Self::judging`]), every position when absent; the unchecked ops
    /// derived from this one drop it.
    judged: Option<BondPositions>,
}

/// Positions of the bond per coupled sector, sorted by sector: a
/// [`LegSelection`]'s runs.
pub(super) type BondPositions = Arc<[(crate::sector::SectorId, symtn_tensors::SelectedRuns)]>;

/// `spec` with its order normalized, or why no op takes it.
fn admitted(spec: Spectral, on_bond: bool) -> Result<Spectral, Error> {
    // Why the gap factor takes no adjoint: its `G` is antisymmetric, so the
    // transpose `(Δ ∘ G)† = Δ† ∘ Gᵀ` needs `−G`, which no kernel is.
    let parts = match spec.part {
        Part::All => true,
        Part::Hermitian | Part::AntiHermitian => matches!(spec.kernel, Kernel::Diff | Kernel::Sum),
        Part::Adjoint => matches!(spec.kernel, Kernel::FromRank | Kernel::ToRank),
    };
    if !parts {
        return Err(Error::Internal(
            "only the gap and sum factors take a Hermitian or anti-Hermitian part of their \
             input, and only the blocks across the rank its adjoint",
        ));
    }
    let checks = match spec.check {
        Check::None => true,
        Check::Cotangent => matches!(
            spec.kernel,
            Kernel::Diff | Kernel::InvCol | Kernel::InvRow | Kernel::RankDiagRe
        ),
        Check::Tangent => matches!(spec.kernel, Kernel::Diff | Kernel::BelowRank),
    };
    if !checks || (spec.check != Check::None && spec.order != 0) {
        return Err(Error::Internal(
            "only first-order gap factors, rank masks and inverse singular values check \
             their input",
        ));
    }
    let maskable = matches!(
        spec.kernel,
        Kernel::Diff | Kernel::Sum | Kernel::InvCol | Kernel::InvRow
    );
    if spec.ranked && !(on_bond && maskable) {
        return Err(Error::Internal(
            "only the gap, sum and inverse singular value factors of a bond block are \
             rank-masked",
        ));
    }
    if spec.ranked && spec.check == Check::Cotangent && spec.kernel != Kernel::Diff {
        return Err(Error::Internal(
            "a rank-masked factor checks only as the gap factor",
        ));
    }
    Ok(Spectral {
        order: if spec.varies() { spec.order } else { 0 },
        ..spec
    })
}

impl SpectralScaleOp {
    /// `spec` on payloads `X` on `space` of tensors with scalar
    /// `D` and the spectrum on the endomorphism `bond`, for the
    /// factorization `operation` under `tol`. `space` is `bond` but for the
    /// column (row) kernels, which take any block whose columns (rows) are
    /// the bond's.
    pub(super) fn new<R, D>(
        space: &BoundDynamicFusionMapSpace<R>,
        bond: &BoundDynamicFusionMapSpace<R>,
        spec: Spectral,
        operation: &'static str,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        let homspace = bond.space().homspace();
        if homspace.codomain() != homspace.domain() {
            return Err(Error::Internal("a spectral scale reads an endomorphism"));
        }
        let spec = admitted(spec, space.space() == bond.space())?;
        Ok(Self {
            x: Side::new::<R, D>(space, bond, spec.along())?,
            bond: Side::new::<R, D>(bond, bond, Along::Both)?,
            terms: Arc::new([Term {
                spec,
                operands: vec![(0, 1.0)],
            }]),
            inputs: 1,
            operation,
            tol,
            judged: None,
        })
    }

    /// The sum of `terms` over `inputs` blocks on the endomorphism `bond`,
    /// the spectrum on it too, in one pass; at most one term checks.
    pub(super) fn sum<R, D>(
        bond: &BoundDynamicFusionMapSpace<R>,
        terms: Vec<Term>,
        inputs: usize,
        operation: &'static str,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        let homspace = bond.space().homspace();
        if homspace.codomain() != homspace.domain() {
            return Err(Error::Internal("a spectral scale reads an endomorphism"));
        }
        let mut admitted_terms = Vec::with_capacity(terms.len());
        for term in terms {
            // Distinct blocks with nonzero weights, which every op the rules
            // derive from the sum keeps.
            let operands = &term.operands;
            let weighted = operands.iter().enumerate().all(|(n, &(input, c))| {
                input < inputs && c != 0.0 && operands[..n].iter().all(|&(seen, _)| seen != input)
            });
            if !term.spec.reads_spectrum() || operands.is_empty() || !weighted {
                return Err(Error::Internal(
                    "a term of a sum of spectral factors reads the spectrum and at least one of \
                     its own blocks, each once with a nonzero weight",
                ));
            }
            // What no sum is built with: a complement factor, whose silence on
            // a block of the bond's extent is `scale_lines`' alone, and a check
            // other than the gap factor's cotangent one.
            let checked = match term.spec.check {
                Check::None => true,
                Check::Cotangent => term.spec.kernel == Kernel::Diff,
                Check::Tangent => false,
            };
            if matches!(term.spec.kernel, Kernel::RankCol | Kernel::RankRow) || !checked {
                return Err(Error::Internal(
                    "a sum of spectral factors takes no complement factor and checks only a gap \
                     factor's cotangent",
                ));
            }
            admitted_terms.push(Term {
                spec: admitted(term.spec, true)?,
                operands: term.operands,
            });
        }
        if admitted_terms.is_empty()
            || admitted_terms
                .iter()
                .filter(|term| term.spec.check != Check::None)
                .count()
                > 1
        {
            return Err(Error::Internal(
                "a sum of spectral factors has a term and at most one check",
            ));
        }
        let side = Side::new::<R, D>(bond, bond, Along::Both)?;
        Ok(Self {
            x: side.clone(),
            bond: side,
            terms: admitted_terms.into(),
            inputs,
            operation,
            tol,
            judged: None,
        })
    }

    /// `s^p` of the spectrum on the endomorphism `bond`: the
    /// [`Kernel::DiagPow`] term with no block, `X = 1`.
    fn power<R, D>(
        bond: &BoundDynamicFusionMapSpace<R>,
        p: f64,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        let side = Side::new::<R, D>(bond, bond, Along::Both)?;
        Ok(Self {
            x: side.clone(),
            bond: side,
            terms: Arc::new([Term {
                spec: Spectral::plain(Kernel::DiagPow(Power::new(p))),
                operands: Vec::new(),
            }]),
            inputs: 0,
            operation: "diagonal_pow",
            tol,
            judged: None,
        })
    }

    /// The op with the check of the SVD tangent ([`Kernel::BelowRank`],
    /// [`Check::Tangent`]) judging only the entries whose gauge reaches the
    /// singular vectors at `judged`: a pair inside the rank with either
    /// index there, an entry past the rank whose index past it is. Why not
    /// a mixed entry with only its index inside the rank judged: the
    /// tangent of that index's vector reads the entries past the rank
    /// summed over all of them, `U₂U₂ᴴ δA v_j / σ_j` (`u_iᴴ δA V₂V₂ᴴ / σ_i`),
    /// which no basis of the vectors past the rank changes.
    pub(super) fn judging(self, judged: Option<BondPositions>) -> Self {
        Self { judged, ..self }
    }

    /// The one term's spec when the op is `S(X) ∘ G` of one block.
    fn single(&self) -> Option<Spectral> {
        match &self.terms[..] {
            [term] if self.inputs == 1 && term.operands == [(0, 1.0)] => Some(term.spec),
            _ => None,
        }
    }

    /// Whether `D` is an input.
    fn reads_spectrum(&self) -> bool {
        self.terms.iter().any(|term| term.spec.reads_spectrum())
    }

    /// The single-block op `spec` with this op's spaces, operation and
    /// tolerances.
    fn with(&self, spec: Spectral) -> Self {
        Self {
            terms: Arc::new([Term {
                spec,
                operands: vec![(0, 1.0)],
            }]),
            inputs: 1,
            judged: None,
            ..self.clone()
        }
    }

    /// `diag(Re ·)` on the bond.
    fn diag_re_on_bond(&self) -> Self {
        Self {
            x: self.bond.clone(),
            ..self.with(Spectral::diag_re())
        }
    }

    /// The unchecked op on the blocks `present` (in that order) alone, the
    /// operands of the others dropped: its derivative toward them. `None`
    /// when no term reads one of them.
    fn on(&self, present: &[usize]) -> Option<Self> {
        let terms: Vec<Term> = self
            .terms
            .iter()
            .filter_map(|term| {
                let operands: Vec<(usize, f64)> = term
                    .operands
                    .iter()
                    .filter_map(|&(input, c)| {
                        present
                            .iter()
                            .position(|&p| p == input)
                            .map(|slot| (slot, c))
                    })
                    .collect();
                (!operands.is_empty()).then_some(Term {
                    spec: Spectral {
                        check: Check::None,
                        ..term.spec
                    },
                    operands,
                })
            })
            .collect();
        (!terms.is_empty()).then(|| Self {
            terms: terms.into(),
            inputs: present.len(),
            judged: None,
            ..self.clone()
        })
    }

    /// The transpose toward block `input`: each term reading it, transposed,
    /// on the cotangent with its coefficient there.
    fn transposed_toward(&self, input: usize) -> Option<Self> {
        let terms: Vec<Term> = self
            .terms
            .iter()
            .filter_map(|term| {
                let &(_, c) = term.operands.iter().find(|&&(i, _)| i == input)?;
                Some(Term {
                    spec: term.spec.transposed(),
                    operands: vec![(0, c)],
                })
            })
            .collect();
        (!terms.is_empty()).then(|| Self {
            terms: terms.into(),
            inputs: 1,
            judged: None,
            ..self.clone()
        })
    }

    /// The derivative toward `D` along `δΛ = diag(Re δD)`: the products
    /// `(side, i)` it reads, `X_i δΛ` for side 0 and `δΛ X_i` for side 1,
    /// and the op on them, each term one order up ([`Spectral::next`]) on
    /// its `C(Σ c X_i) = Σ c (a X_i δΛ + b δΛ X_i)`, `[a, b]` its
    /// [`Spectral::sides`]. Terms that read one block share its products; a
    /// term constant in `D` reads none and is left out.
    fn along_spectrum(
        &self,
        role: SemanticAdRuleRole,
    ) -> Result<(Vec<(usize, usize)>, Self), SemanticAdError> {
        let mut products: Vec<(usize, usize)> = Vec::new();
        let mut terms = Vec::new();
        for term in self.terms.iter() {
            let mut operands = Vec::new();
            for &(input, c) in &term.operands {
                for (side, a) in term.spec.sides().into_iter().enumerate() {
                    if a == 0.0 {
                        continue;
                    }
                    let product = (side, input);
                    let slot = products
                        .iter()
                        .position(|&seen| seen == product)
                        .unwrap_or_else(|| {
                            products.push(product);
                            products.len() - 1
                        });
                    operands.push((slot, c * a));
                }
            }
            if !operands.is_empty() {
                terms.push(Term {
                    spec: term.spec.next(role)?,
                    operands,
                });
            }
        }
        let next = Self {
            terms: terms.into(),
            inputs: products.len(),
            judged: None,
            ..self.clone()
        };
        Ok((products, next))
    }

    /// The product `X·Λ` (`side` 0) or `Λ·X` (`side` 1).
    fn product(
        &self,
        side: usize,
        role: SemanticAdRuleRole,
    ) -> Result<&ContractOp, SemanticAdError> {
        self.x.products[side].as_ref().ok_or_else(|| {
            invariant(
                SPECTRAL_SCALE_FAMILY,
                role,
                "a spectral scale's product with the bond is defined",
            )
        })
    }

    /// The `r` with `self = r · other`, for two ops on one block whose
    /// weights are nonzero ([`Self::along_spectrum`]'s transposes).
    fn ratio(&self, other: &Self) -> Option<f64> {
        let weights = |op: &Self| -> Vec<(Spectral, f64)> {
            op.terms
                .iter()
                .flat_map(|term| term.operands.iter().map(|&(_, c)| (term.spec, c)))
                .collect()
        };
        let (mine, theirs) = (weights(self), weights(other));
        let r = mine.first()?.1 / theirs.first()?.1;
        let scaled = theirs.into_iter().map(|(spec, c)| (spec, r * c));
        mine.into_iter().eq(scaled).then_some(r)
    }
}

/// Records `spec` of `x` (and the spectrum `d`, absent for
/// [`Kernel::DiagRe`]) on `x`'s space, with the bond `d`'s space (`x`'s
/// for `DiagRe`).
#[cfg(test)]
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
    if spec.reads_spectrum() != d.is_some() {
        return Err(Error::Internal(
            "a spectral scale reads, unless it is diag(Re ·), its spectrum",
        ));
    }
    let bond = d.map_or(space, |d| d.logical_space());
    let op = SpectralScaleOp::new::<R, D>(space, bond, spec, operation, tol)?;
    let mut inputs = vec![payload(x)?];
    if let Some(d) = d {
        inputs.push(payload(d)?);
    }
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(TensorMap::published(space.clone(), Tracked { value }))
}

/// Records the sum of `terms` over the blocks `xs` of the bond `d`'s space.
#[cfg(test)]
pub(super) fn spectral_sum<R, D>(
    engines: &mut Engines<'_>,
    xs: &[&TensorMap<R, D, Tracked>],
    d: &TensorMap<R, D, Tracked>,
    terms: Vec<Term>,
    operation: &'static str,
    tol: FactorizationAdTol,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let bond = d.logical_space();
    let op = SpectralScaleOp::sum::<R, D>(bond, terms, xs.len(), operation, tol)?;
    let mut inputs = xs
        .iter()
        .map(|x| payload(x))
        .collect::<Result<Vec<_>, _>>()?;
    inputs.push(payload(d)?);
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(TensorMap::published(bond.clone(), Tracked { value }))
}

impl SymtnOp for SpectralScaleOp {
    const FAMILY: &'static str = SPECTRAL_SCALE_FAMILY;

    fn arity(&self) -> usize {
        self.inputs + usize::from(self.reads_spectrum())
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.x.key(hasher);
        self.bond.key(hasher);
        hasher.write_usize(self.inputs);
        for term in self.terms.iter() {
            std::hash::Hash::hash(&term.spec, &mut HasherRef(hasher));
            for &(input, c) in &term.operands {
                hasher.write_usize(input);
                hasher.write_u64(c.to_bits());
            }
        }
        hasher.write(self.operation.as_bytes());
        hash_tol(hasher, self.tol);
        hasher.write_u8(u8::from(self.judged.is_some()));
        if let Some(judged) = &self.judged {
            std::hash::Hash::hash(&judged[..], &mut HasherRef(hasher));
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.x.same(&other.x)
            && self.bond.same(&other.bond)
            && self.inputs == other.inputs
            && self.terms == other.terms
            && self.operation == other.operation
            && self.tol == other.tol
            && self.judged == other.judged
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        same_as_input(ctx)
    }
}

extension_op!(SpectralScaleOp);

/// The executor of [`SpectralScaleOp`]: one pass over every sector's
/// blocks, judging or cautioning the checked term's input when one checks.
pub(super) fn execute_spectral_scale(
    op: &SpectralScaleOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != op.arity() {
        return Err(tenferro_tensor::Error::invalid_argument(
            SPECTRAL_SCALE_FAMILY,
            "inputs",
            "the blocks, and the spectrum unless the kernel is diag(Re ·)",
        ));
    }
    let (xs, d) = inputs.split_at(op.inputs);
    let check = op
        .terms
        .iter()
        .map(|term| term.spec.check)
        .find(|&check| check != Check::None)
        .unwrap_or(Check::None);
    let log = checked_log(SPECTRAL_SCALE_FAMILY, check)?;
    let lines = op
        .single()
        .filter(|spec| spec.part == Part::All && !spec.ranked && spec.along() != Along::Both);
    // `D` is the first input when no block is (the power).
    with_dtype!(inputs[0].dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let xs = xs
            .iter()
            .map(|x| x.as_slice::<D>())
            .collect::<tenferro_tensor::Result<Vec<_>>>()?;
        let d = d.first().map(|d| d.as_slice::<D>()).transpose()?;
        let out = match lines {
            Some(spec) => scale_lines(op, spec, xs[0], d, check, log.as_ref())?,
            None => columns(op, &xs, d, check, log.as_ref())?,
        };
        payload_output(out)
    })
}

/// Runs `pass` on every sector's block of `op`'s `X` with the sector's
/// spectrum (empty when `D` is not an input) and a fresh finding, then
/// judges the finding as `check` asks.
fn each_sector<D: TensorScalar>(
    op: &SpectralScaleOp,
    d: Option<&[D]>,
    check: Check,
    log: Option<&LogHandle>,
    mut pass: impl FnMut(&Block, &[f64], &mut Finding) -> tenferro_tensor::Result<()>,
) -> tenferro_tensor::Result<()> {
    // One spectrum buffer for every sector: `Finding` reads it by index.
    let mut values = Vec::new();
    for block in op.x.blocks.iter() {
        match d {
            Some(d) => read_spectrum(d, block.bond, block.k, &mut values),
            None => values.clear(),
        }
        let mut finding = match check {
            Check::Tangent => Finding::of_tangent(),
            _ => Finding::new(),
        };
        pass(block, &values, &mut finding)?;
        if let Some(log) = log {
            judge(
                SPECTRAL_SCALE_FAMILY,
                log,
                check,
                &finding,
                op.operation,
                block.coupled,
                op.tol,
            )?;
        }
    }
    Ok(())
}

/// Every term over every sector, column by column: each part of a block
/// the terms read off the diagonal gathered once per column, each term's
/// factor `G_·j` filled once per column (`g(σ_j ∓ σ_i)` of the pair
/// kernels, `r_i c_j` of the others) and its weighted parts, scaled by it,
/// accumulated into the output in the payload's scalar. The diagonal
/// kernels read the diagonal alone, the power with no block writing its
/// factor itself.
///
/// An entry the rank mask drops is multiplied by a zero factor rather than
/// skipped: one loop for every kernel, at the cost that a non-finite entry
/// there gives NaN instead of zero. A finite input never reaches that.
fn columns<D: TensorScalar>(
    op: &SpectralScaleOp,
    xs: &[&[D]],
    d: Option<&[D]>,
    check: Check,
    log: Option<&LogHandle>,
) -> tenferro_tensor::Result<Vec<D>> {
    // The diagonal kernels read the diagonal alone; the others run column by
    // column.
    let (diagonal, terms): (SmallVec<[&Term; 8]>, SmallVec<[&Term; 8]>) =
        op.terms.iter().partition(|term| {
            matches!(
                term.spec.kernel,
                Kernel::DiagRe | Kernel::RankDiagRe | Kernel::DiagPow(_)
            )
        });
    // The distinct `(part, block)` lines, and the column terms' operands in
    // term order as `(line, c)`; the SVD tangent's check also reads its
    // block's Hermitian part.
    let mut parts: SmallVec<[(Part, usize); 8]> = SmallVec::new();
    let mut line_of = |part: Part, input: usize| {
        parts
            .iter()
            .position(|&read| read == (part, input))
            .unwrap_or_else(|| {
                parts.push((part, input));
                parts.len() - 1
            })
    };
    let reads: SmallVec<[(usize, f64); 8]> = terms
        .iter()
        .flat_map(|term| {
            term.operands
                .iter()
                .map(move |&(input, c)| (term.spec.part, input, c))
        })
        .map(|(part, input, c)| (line_of(part, input), c))
        .collect();
    let hermitian = terms
        .iter()
        .find(|term| (term.spec.kernel, term.spec.check) == (Kernel::BelowRank, Check::Tangent))
        .map(|term| line_of(Part::Hermitian, term.operands[0].0));
    let zero = D::from_real(0.0);
    // Whether each bond position of the sector is judged, read only by a
    // masked SVD tangent check.
    let masked = hermitian.is_some() && op.judged.is_some();
    let mut mask_scratch = Vec::new();
    // `X`'s space is `D`'s when no block is an input.
    let mut out = vec![zero; xs.first().copied().or(d).map_or(0, <[D]>::len)];
    // Scratch, one buffer per scalar: the column terms' row and column
    // factors and one column's pair factor; the gathered lines and one
    // term's weighted parts.
    let (mut factors, mut lines) = (Vec::new(), Vec::new());
    each_sector(op, d, check, log, |block, values, finding| {
        let &Block {
            start, rows, cols, ..
        } = block;
        let tol = op.tol;
        let past = |i: usize| past_rank(values[i], tol);
        let mask = match &op.judged {
            Some(positions) if masked => {
                mask_scratch.clear();
                mask_scratch.resize(block.k, false);
                if let Ok(at) = positions.binary_search_by_key(&block.coupled, |(id, _)| *id) {
                    for position in positions[at].1.iter().cloned().flatten() {
                        mask_scratch[position] = true;
                    }
                }
                Some(&mask_scratch[..])
            }
            _ => None,
        };
        let judged = |l: usize| mask.is_none_or(|mask| mask[l]);
        factors.clear();
        for term in &terms {
            factors.extend((0..rows).map(|i| term.spec.line(values, Along::Rows, i, tol)));
        }
        for term in &terms {
            factors.extend((0..cols).map(|j| term.spec.line(values, Along::Cols, j, tol)));
        }
        factors.resize(terms.len() * (rows + cols) + rows, 0.0);
        let (r, rest) = factors.split_at_mut(terms.len() * rows);
        let (c, g) = rest.split_at_mut(terms.len() * cols);
        lines.resize((parts.len() + 1) * rows, zero);
        let (gathered, z) = lines.split_at_mut(parts.len() * rows);
        for j in 0..cols {
            for (&(part, input), line) in parts.iter().zip(gathered.chunks_exact_mut(rows.max(1))) {
                part.gather(&xs[input][start..start + rows * cols], j, line);
            }
            let line = |at: usize| &gathered[at * rows..][..rows];
            let column = &mut out[start + j * rows..][..rows];
            let mut next = 0;
            for (t, term) in terms.iter().enumerate() {
                let spec = term.spec;
                let reads = &reads[next..next + term.operands.len()];
                next += reads.len();
                let Some((&(first, weight), rest)) = reads.split_first() else {
                    return Err(tenferro_tensor::Error::invalid_argument(
                        SPECTRAL_SCALE_FAMILY,
                        "terms",
                        "a term weights at least one block",
                    ));
                };
                for (z, &x) in z.iter_mut().zip(line(first)) {
                    *z = x.scale_by_coefficient(weight);
                }
                for &(at, weight) in rest {
                    for (z, &x) in z.iter_mut().zip(line(at)) {
                        *z = *z + x.scale_by_coefficient(weight);
                    }
                }
                let (r, cj) = (&r[t * rows..][..rows], c[t * cols + j]);
                let rows_z = column.iter_mut().zip(r).zip(&*z);
                if spec.pairs() {
                    spec.fill_pairs(values, j, tol, g);
                    for (((slot, &r), &z), &g) in rows_z.zip(&*g) {
                        *slot = *slot + z.scale_by_coefficient(g * (r * cj));
                    }
                } else {
                    for ((slot, &r), &z) in rows_z {
                        *slot = *slot + z.scale_by_coefficient(r * cj);
                    }
                }
                match (spec.kernel, spec.check, hermitian) {
                    (Kernel::Diff, Check::Cotangent | Check::Tangent, _) => {
                        for (i, z) in z.iter().enumerate() {
                            if !(spec.ranked && (past(i) || past(j))) {
                                finding.pair(values, (i, j), || z.abs_value(), tol);
                            }
                        }
                    }
                    // Past the rank on either side, `K` is a gauge; inside
                    // it, its Hermitian part is divided by the gap.
                    (Kernel::BelowRank, Check::Tangent, Some(h)) => {
                        let h = line(h);
                        for (i, (z, h)) in z.iter().zip(h).enumerate() {
                            let gauge = |l: usize| judged(l) && past(l);
                            if past(i) || past(j) {
                                if gauge(i) || gauge(j) {
                                    finding.gauge_residual =
                                        finding.gauge_residual.max(z.abs_value());
                                }
                            } else if judged(i) || judged(j) {
                                finding.pair(values, (i, j), || h.abs_value(), tol);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for term in &diagonal {
            for i in 0..rows.min(cols) {
                let at = start + i + i * rows;
                // A term with no block is the power itself, `X = 1`.
                let z = term
                    .operands
                    .iter()
                    .map(|&(input, c)| xs[input][at].scale_by_coefficient(c))
                    .reduce(|z, w| z + w)
                    .unwrap_or(D::from_real(1.0));
                let Some(factor) = term.spec.diagonal(values, i, tol) else {
                    let dropped = match term.spec.kernel {
                        Kernel::DiagPow(_) => z.widen_complex().re.abs(),
                        _ => z.abs_value(),
                    };
                    if term.spec.check != Check::None {
                        finding.gauge_residual = finding.gauge_residual.max(dropped);
                    }
                    continue;
                };
                out[at] = out[at] + D::from_real(z.widen_complex().re * factor);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// A column (row) kernel on all of one block: each column (row) scaled by
/// its factor in the payload's own scalar, the entries the kernel drops past
/// the rank read once for the check. Why apart from [`columns`]: the block
/// is `U`- or `Vᴴ`-sized, as large as the source, and needs no gathered
/// part and no factor line per column.
fn scale_lines<D: TensorScalar>(
    op: &SpectralScaleOp,
    spec: Spectral,
    x: &[D],
    d: Option<&[D]>,
    check: Check,
    log: Option<&LogHandle>,
) -> tenferro_tensor::Result<Vec<D>> {
    let mut out = vec![D::from_real(0.0); x.len()];
    let mut line = Vec::new();
    let along = spec.along();
    let checked = check == Check::Cotangent;
    each_sector(op, d, check, log, |block, values, finding| {
        let &Block {
            start,
            rows,
            cols,
            k,
            ..
        } = block;
        let silent = match spec.kernel {
            Kernel::RankCol => rows == k,
            Kernel::RankRow => cols == k,
            _ => false,
        };
        let past = |l: usize| past_rank(values[l], op.tol);
        line.clear();
        line.extend(
            (0..if along == Along::Cols { cols } else { rows }).map(|l| {
                D::from_real(if silent {
                    0.0
                } else {
                    spec.line(values, along, l, op.tol)
                })
            }),
        );
        let block = &x[start..start + rows * cols];
        let target = &mut out[start..start + rows * cols];
        for (j, (column, written)) in block
            .chunks(rows.max(1))
            .zip(target.chunks_mut(rows.max(1)))
            .enumerate()
        {
            if along == Along::Cols {
                let g = line[j];
                for (slot, value) in written.iter_mut().zip(column) {
                    *slot = *value * g;
                }
                if checked && past(j) {
                    for value in column {
                        finding.gauge_residual = finding.gauge_residual.max(value.abs_value());
                    }
                }
            } else {
                for ((slot, value), &g) in written.iter_mut().zip(column).zip(&line) {
                    *slot = *value * g;
                }
                if checked {
                    for (i, value) in column.iter().enumerate() {
                        if past(i) {
                            finding.gauge_residual = finding.gauge_residual.max(value.abs_value());
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// The rules of [`SpectralScaleOp`], each emitting only this family,
/// `compose` and `combine`. With `Z_t = Σ_i c_ti X_i`, `G_t' = g⁽ᵏ⁺¹⁾(φ)`,
/// `φ_ij = λ_j ∓ λ_i` (`λ_j` for the column kernels, `λ_i` for the row
/// kernels), `δΛ = diag(Re δD)` (the op reads only `D`'s real diagonal) and
/// `C_t(Y) = a_t Y δΛ + b_t δΛ Y` ([`Spectral::sides`]):
///
/// - tangent: `Σ_t S_t(δZ_t) ∘ G_t + Σ_t S̃_t(C_t(Z_t)) ∘ G_t'`, each sum
///   one op. The second reads the products `X_i δΛ` and `δΛ X_i`, one of
///   each per block whatever the number of terms, because every part is
///   linear over the real weights ([`SpectralScaleOp::along_spectrum`]);
/// - transpose toward `X_i`: the terms reading it on `Δ`
///   ([`Spectral::transposed`]);
/// - transpose toward `D`: the transpose of that second op toward its
///   products, `W` and `W'`, then of the products, by `Re⟨W, X δΛ⟩ =
///   Re⟨X† W, δΛ⟩` and `Re⟨W', δΛ X⟩ = Re⟨W' X†, δΛ⟩`:
///   `diag(Re Σ_i (X_i† W_i + W_i' X_i†))` on the bond. Factors `W` equal
///   up to a real scale are one op, the scale moved to the product, as
///   `W' = −W` for a lone gap factor.
///
/// MatrixAlgebraKit has no second-order rule to follow: both are the
/// derivative of the op itself.
///
/// `diag(Re ·)` is linear and self-adjoint, its own transpose. The power
/// with no block, `G(D)` alone, has tangent `P₁(δD)` and transpose `P₁(Δ)`
/// toward `D` (`P_k` its order-`k` op), each checked where the power is
/// cut: TensorKit's `rrule` of `sqrt(::DiagonalTensorMap)`, the scalar
/// derivative on the projected diagonal (`ext/TensorKitChainRulesCoreExt/
/// linalg.jl:167-185`).
#[derive(Debug)]
pub(super) struct SpectralScaleRule;

impl SemanticLinearizeRule for SpectralScaleRule {
    fn family_id(&self) -> &'static str {
        SPECTRAL_SCALE_FAMILY
    }

    /// The op is linear in its blocks, so their part is the op itself,
    /// unchecked, on the present tangents; the part toward `D` is one op on
    /// the blocks' products with `δΛ`.
    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let role = SemanticAdRuleRole::Linearize;
        let op = rule_payload::<SpectralScaleOp>(request.op(), role)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let (primal, tangents) = (request.primal_inputs(), request.tangent_inputs());
        let d = op.reads_spectrum().then(|| primal[op.inputs]);
        let mut terms = Vec::new();
        let present: Vec<usize> = (0..op.inputs)
            .filter(|&input| matches!(tangents[input], AdValue::Value(_)))
            .collect();
        if let Some(linear) = op.on(&present) {
            let mut inputs: Vec<ProgramValue> = present
                .iter()
                .filter_map(|&input| match tangents[input] {
                    AdValue::Value(value) => Some(value),
                    AdValue::Absent => None,
                })
                .collect();
            inputs.extend(d);
            terms.push(emit(builder, linear, &inputs)?);
        }
        if let (Some(d), Some(&AdValue::Value(dd))) = (d, tangents.get(op.inputs)) {
            // The power, `X = 1`: `P₁(δD)`, which reads `δD`'s real diagonal
            // itself, its cut judged.
            for term in op.terms.iter().filter(|term| term.operands.is_empty()) {
                let checked = Spectral {
                    check: Check::Tangent,
                    ..term.spec.next(role)?
                };
                terms.push(emit(builder, op.with(checked), &[dd, d])?);
            }
            let (products, next) = op.along_spectrum(role)?;
            if !products.is_empty() {
                let lambda = emit(builder, op.diag_re_on_bond(), &[dd])?;
                let mut inputs = Vec::with_capacity(products.len() + 1);
                for (side, input) in products {
                    let x = primal[input];
                    let operands = if side == 0 { [x, lambda] } else { [lambda, x] };
                    inputs.push(emit(builder, op.product(side, role)?.clone(), &operands)?);
                }
                inputs.push(d);
                terms.push(emit(builder, next, &inputs)?);
            }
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
        let role = SemanticAdRuleRole::LinearTranspose;
        let op = rule_payload::<SpectralScaleOp>(request.op(), role)?;
        let mut result = vec![AdValue::Absent; op.arity()];
        let AdValue::Value(delta) = request.cotangent_outputs()[0] else {
            return Ok(result.into_boxed_slice());
        };
        let d = if op.reads_spectrum() {
            Some(request.primal_input_value(op.inputs)?)
        } else {
            None
        };
        for (input, slot) in result.iter_mut().enumerate().take(op.inputs) {
            if !request.active_inputs()[input] {
                continue;
            }
            if let Some(transposed) = op.transposed_toward(input) {
                let mut inputs = vec![delta];
                inputs.extend(d);
                *slot = AdValue::Value(emit(builder, transposed, &inputs)?);
            }
        }
        if let (Some(d), Some(true)) = (d, request.active_inputs().get(op.inputs).copied()) {
            let mut terms = Vec::new();
            // The power, `X = 1`: `Re⟨Δ, P₁(δD)⟩ = Re⟨P₁(Δ), δD⟩`, `P₁(Δ)`
            // real and diagonal on the bond, its cut judged.
            for term in op.terms.iter().filter(|term| term.operands.is_empty()) {
                let checked = Spectral {
                    check: Check::Cotangent,
                    ..term.spec.next(role)?.transposed()
                };
                terms.push(emit(builder, op.with(checked), &[delta, d])?);
            }
            let (products, next) = op.along_spectrum(role)?;
            let mut factors: Vec<(SpectralScaleOp, ProgramValue)> = Vec::new();
            let mut total = None;
            for (slot, (side, input)) in products.into_iter().enumerate() {
                let factor = next.transposed_toward(slot).ok_or_else(|| {
                    invariant(
                        SPECTRAL_SCALE_FAMILY,
                        role,
                        "a term reads every product with the spectrum's tangent",
                    )
                })?;
                let shared = factors
                    .iter()
                    .find_map(|(emitted, w)| factor.ratio(emitted).map(|r| (r, *w)));
                let (r, w) = match shared {
                    Some(shared) => shared,
                    None => {
                        let w = emit(builder, factor.clone(), &[delta, d])?;
                        factors.push((factor, w));
                        (1.0, w)
                    }
                };
                let x = request.primal_input_value(input)?;
                let product = op.product(side, role)?.transpose(1 - side, builder, w, x)?;
                total = Some(match total {
                    // The first product's factor is its own: `r = 1`.
                    None => product,
                    Some(total) => emit(builder, combine(1.0, Some(r)), &[total, product])?,
                });
            }
            if let Some(total) = total {
                terms.push(emit(builder, op.diag_re_on_bond(), &[total])?);
            }
            result[op.inputs] = sum(builder, terms)?;
        }
        Ok(result.into_boxed_slice())
    }
}

impl<R, D> TensorMap<R, D, Tracked>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    /// `x^p` of every value of a real diagonal factor, tracked: `u ∘ √s`
    /// is `u.compose(cx, &s.diagonal_pow(cx, 0.5)?)`.
    ///
    /// The receiver is a rank-(1,1) `V ← V` map whose payload is a real
    /// diagonal: `s` of [`TensorMap::svd_compact`] or [`TensorMap::svd_trunc`],
    /// `d` of [`TensorMap::eigh_full`], another power, or a variable or constant
    /// built from such data. The result is a real diagonal on the same
    /// space. Host storage has the same method on a compact diagonal, with
    /// the same values except below `rank_atol`.
    ///
    /// A negative power of a value with `|x| < rank_atol` (the session's
    /// [`FactorizationAdTol::rank_atol`]) is zero, as TensorKit's
    /// `pinv(d; atol = rank_atol)` (an `atol > 0` sets its relative
    /// tolerance to zero), where TensorKit's `inv(d)` and the Host
    /// method are the IEEE result (infinite at a real exact zero);
    /// elsewhere the value
    /// is TensorKit's elementwise `sqrt`/`inv` of a `DiagonalTensorMap`.
    /// Every derivative `p(p−1)…(p−k+1) x^(p−k)` is cut the same way. A
    /// first-order tangent through a cut value records a [`Caution`]
    /// (never refused); a cotangent on one is refused with
    /// [`Error::GaugeDependentCotangent`] under
    /// [`DegeneracyPolicy::Strict`] and cautioned under
    /// [`DegeneracyPolicy::Broadened`]. A cut that first appears at a
    /// higher order (`1 < p < 2`, not an integer, at second order) is not
    /// judged and differentiates to zero there.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `p` is not finite, `cx` is not an
    /// [`AdSession`], [`AdSession::set_factorization_tol`] was not called,
    /// the receiver is not a `V ← V` map, it has a nonzero entry off the
    /// diagonal or a nonzero imaginary part on it, or a negative value with
    /// `p` not an integer.
    ///
    /// # Complexity
    ///
    /// `Σ_c k_c` powers and one dense `Σ_c k_c²` output, the size of the
    /// tracked receiver; one validation read of the receiver.
    pub fn diagonal_pow(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        p: f64,
    ) -> Result<Self, Error> {
        if !p.is_finite() {
            return Err(Error::InvalidArgument(
                "diagonal_pow requires a finite power".into(),
            ));
        }
        let engines = &mut cx.engines();
        let tol = session_tol(engines)?;
        let space = self.logical_space();
        if !is_diagonal_bond_space(space.space()) {
            return Err(Error::InvalidArgument(
                "diagonal_pow requires a rank-(1,1) V <- V map".into(),
            ));
        }
        let refused = |reason: &str| Err(Error::InvalidArgument(format!("diagonal_pow {reason}")));
        check_payload(self, |data| {
            for region in regions(space)?.iter() {
                let k = region.rows();
                for (at, value) in data[region.range()].iter().enumerate() {
                    let value = value.widen_complex();
                    let diagonal = at % (k + 1) == 0;
                    if (!diagonal && value != Complex64::ZERO) || value.im != 0.0 {
                        return refused("requires a real diagonal");
                    }
                    if value.re < 0.0 && p.fract() != 0.0 {
                        return refused("of a negative value requires an integer power");
                    }
                }
            }
            Ok(())
        })?;
        let op = SpectralScaleOp::power::<R, D>(space, p, tol)?;
        let value = record(engines, Arc::new(op), &[payload(self)?])?;
        Ok(TensorMap::published(space.clone(), Tracked { value }))
    }
}
