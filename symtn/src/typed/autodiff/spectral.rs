//! `SpectralScaleOp`: per coupled sector, `S(X) ∘ G`, the elementwise
//! product of a part `S(X)` of a block (all of it, its Hermitian or its
//! anti-Hermitian part) with a matrix `G` of spectral functions of the
//! tracked spectrum `D`, the real diagonal of a dense payload on a bond. It
//! is the factor a factorization's derivative rules multiply by:
//! MatrixAlgebraKit's `inv_safe` gap factor `F_ij = 1/(λ_j − λ_i)`
//! (MatrixAlgebraKit 0.6.12
//! `src/pullbacks/eigh.jl:31`, `src/pushforwards/eigh.jl:13`) and sum factor
//! `1/(σ_i + σ_j)` (`src/pullbacks/svd.jl:85`, `src/pushforwards/svd.jl:
//! 28`), the column factor `1/s_j` of the phase-gauge correction
//! (`src/pushforwards/eigh.jl:17`), the inverse singular values of the SVD's
//! complement terms and its rank masks (`src/pushforwards/svd.jl:12-56`)
//! and pullback (`src/pullbacks/svd.jl:93, 172-179`), their derivatives,
//! and the real diagonal `diag(Re X)` (`src/pushforwards/eigh.jl:10`).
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

use super::contract::ContractOp;
use super::factor::{anti_hermitian, hash_tol, inverse_gap, regions, Finding};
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
}

impl Part {
    /// `S(x)` at `(i, j)` of the column-major block `x` with `rows` rows
    /// (square unless the part is all of it).
    fn of<D: TensorScalar>(self, x: &[D], rows: usize, (i, j): (usize, usize)) -> Complex64 {
        let at = |i: usize, j: usize| x[i + j * rows].widen_complex();
        match self {
            Self::All => at(i, j),
            Self::Hermitian => (at(i, j) + at(j, i).conj()) * 0.5,
            Self::AntiHermitian => anti_hermitian(x, rows, i, j),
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
    /// `Strict` refuses and `Broadened` cautions. On the gap factor, `S(X)`'s
    /// degenerate pairs; on [`Kernel::InvCol`] ([`Kernel::InvRow`]), the
    /// entries in a column (row) past the rank; on [`Kernel::RankDiagRe`],
    /// the complex modulus of the diagonal past it.
    Cotangent,
    /// `X` is a tangent: [`Finding::caution`] under either policy, never a
    /// refusal, with the diagonal left out of the gauge residual
    /// ([`Finding::of_tangent`]): `K_ii` is the value's tangent. On the gap
    /// factor, `S(X)`'s degenerate pairs; on [`Kernel::BelowRank`], the SVD
    /// tangent `K = U†δA V`: the degenerate pairs of its Hermitian part
    /// inside the rank (the part MatrixAlgebraKit divides by the gap,
    /// `src/pushforwards/svd.jl:27`), and every entry in a row or column
    /// past the rank. The singular vectors past the rank of a
    /// rank-deficient sector are a gauge, so those entries depend on the
    /// basis the decomposition chose there: the pushforward reads the
    /// mixed blocks through the complement and gauge terms and drops only
    /// the block past the rank on both sides, `K₂₂`.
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
    /// `C(S(X)) = S̃(C(X))` with `S̃` exchanged for `Diff` only. For the
    /// column and row kernels, `C(Y) = YΛ` or `ΛY` and `S` is all of `X`.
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

    /// The coefficients of `YΛ` and `ΛY` in `C(Y)`: `δφ_ij = δλ_j ∓ δλ_i`
    /// for `φ_ij = λ_j ∓ λ_i`, `δλ_j` for the column kernels (`φ_ij =
    /// λ_j`), `δλ_i` for the row kernel.
    fn sides(self) -> [Option<Complex64>; 2] {
        let one = Some(Complex64::ONE);
        match self.kernel {
            Kernel::Diff => [one, Some(-Complex64::ONE)],
            Kernel::Sum => [one, one],
            Kernel::Col | Kernel::ColValue | Kernel::RankCol | Kernel::InvCol | Kernel::ToRank => {
                [one, None]
            }
            Kernel::RankRow | Kernel::InvRow | Kernel::FromRank => [None, one],
            Kernel::DiagRe | Kernel::BelowRank | Kernel::RankDiagRe => [None, None],
        }
    }

    /// `G_ij` for the spectrum `values`.
    fn factor(self, values: &[f64], (i, j): (usize, usize), tol: FactorizationAdTol) -> f64 {
        let rank_cut = FactorizationAdTol {
            degeneracy_atol: tol.rank_atol,
            ..NO_CUT
        };
        let inside = |i: usize| values[i] >= tol.rank_atol;
        if self.ranked && !(inside(i) && inside(j)) {
            return 0.0;
        }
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
            Kernel::Col => inverse_derivative(values[j], self.order, None, NO_CUT),
            Kernel::ColValue => match self.order {
                0 => values[j],
                1 => 1.0,
                _ => 0.0,
            },
            Kernel::RankCol | Kernel::InvCol => {
                inverse_derivative(values[j], self.order, None, rank_cut)
            }
            Kernel::RankRow | Kernel::InvRow => {
                inverse_derivative(values[i], self.order, None, rank_cut)
            }
            Kernel::BelowRank => f64::from(u8::from(inside(i) && inside(j))),
            Kernel::RankDiagRe => f64::from(u8::from(i == j && inside(i))),
            Kernel::FromRank if inside(i) && !inside(j) => {
                inverse_derivative(values[i], self.order, None, rank_cut)
            }
            Kernel::ToRank if !inside(i) && inside(j) => {
                inverse_derivative(values[j], self.order, None, rank_cut)
            }
            Kernel::FromRank | Kernel::ToRank => 0.0,
        }
    }
}

/// The tolerances of the column factor: no cut but at zero.
const NO_CUT: FactorizationAdTol = FactorizationAdTol {
    degeneracy_atol: 0.0,
    rank_atol: 0.0,
    gauge_atol: 0.0,
    policy: DegeneracyPolicy::Strict,
};

/// `g⁽ᵏ⁾(x)` for `g = inv_safe(·, degeneracy_atol)` (`epsilon` absent) or
/// `g(x) = x/(x² + ε)`: `(−1)ᵏ k!/xᵏ⁺¹` above the cut and zero below it
/// (and at `x = 0` when the cut is zero), or `Re[(−1)ᵏ k!/(x + i√ε)ᵏ⁺¹]`,
/// since `x/(x² + ε) = Re 1/(x + i√ε)` and differentiation in real `x`
/// commutes with `Re`. Order zero is the first-order pullback's own factor.
fn inverse_derivative(x: f64, order: u8, epsilon: Option<f64>, tol: FactorizationAdTol) -> f64 {
    let cut = x.abs() < tol.degeneracy_atol || x == 0.0;
    if order == 0 {
        return match epsilon {
            None if cut => 0.0,
            None => x.recip(),
            Some(_) => inverse_gap(x, 0.0, tol).0,
        };
    }
    let k = i32::from(order);
    let signed_factorial = (1..=k).fold(1.0, |product, n| -product * f64::from(n));
    match epsilon {
        None if cut => 0.0,
        None => signed_factorial / x.powi(k + 1),
        Some(epsilon) => signed_factorial * Complex64::new(x, epsilon.sqrt()).powi(-(k + 1)).re,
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
        runtime: &Runtime,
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
        let blocks = regions(space)?
            .iter()
            .map(|region| {
                let partner = bond_regions
                    .iter()
                    .find(|b| b.coupled() == region.coupled())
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
            ContractOp::compose::<R, D>(runtime, operands.map(|space| (space, false)), space)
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
/// sector, as the SVD pullback's middle factor does.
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
}

/// `spec` with its order normalized, or why no op takes it.
fn admitted(spec: Spectral, on_bond: bool) -> Result<Spectral, Error> {
    if !matches!(spec.kernel, Kernel::Diff | Kernel::Sum) && spec.part != Part::All {
        return Err(Error::Internal(
            "only the gap and sum factors take a part of their input",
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
    if spec.ranked && !(on_bond && spec.reads_spectrum()) {
        return Err(Error::Internal(
            "a rank-masked spectral factor reads a block of the bond",
        ));
    }
    Ok(Spectral {
        order: if spec.varies() { spec.order } else { 0 },
        ..spec
    })
}

impl SpectralScaleOp {
    /// `spec` on payloads `X` on `space` of `runtime`'s tensors with scalar
    /// `D` and the spectrum on the endomorphism `bond`, for the
    /// factorization `operation` under `tol`. `space` is `bond` but for the
    /// column (row) kernels, which take any block whose columns (rows) are
    /// the bond's.
    pub(super) fn new<R, D>(
        runtime: &Runtime,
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
            x: Side::new::<R, D>(runtime, space, bond, spec.along())?,
            bond: Side::new::<R, D>(runtime, bond, bond, Along::Both)?,
            terms: Arc::new([Term {
                spec,
                operands: vec![(0, 1.0)],
            }]),
            inputs: 1,
            operation,
            tol,
        })
    }

    /// The sum of `terms` over `inputs` blocks on the endomorphism `bond`,
    /// the spectrum on it too, in one pass; at most one term checks.
    pub(super) fn sum<R, D>(
        runtime: &Runtime,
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
            if !term.spec.reads_spectrum()
                || term.operands.is_empty()
                || term.operands.iter().any(|&(input, _)| input >= inputs)
            {
                return Err(Error::Internal(
                    "a sum of spectral factors reads the spectrum and its own blocks",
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
        let side = Side::new::<R, D>(runtime, bond, bond, Along::Both)?;
        Ok(Self {
            x: side.clone(),
            bond: side,
            terms: admitted_terms.into(),
            inputs,
            operation,
            tol,
        })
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
            ..self.clone()
        })
    }

    /// The transpose toward block `input`: each term reading it, transposed,
    /// on the cotangent with the sum of its coefficients there.
    fn transposed_toward(&self, input: usize) -> Option<Self> {
        let terms: Vec<Term> = self
            .terms
            .iter()
            .filter_map(|term| {
                let c: Vec<f64> = term
                    .operands
                    .iter()
                    .filter(|&&(i, _)| i == input)
                    .map(|&(_, c)| c)
                    .collect();
                (!c.is_empty()).then(|| Term {
                    spec: term.spec.transposed(),
                    operands: vec![(0, c.iter().sum())],
                })
            })
            .collect();
        (!terms.is_empty()).then(|| Self {
            terms: terms.into(),
            inputs: 1,
            ..self.clone()
        })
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
    let op = SpectralScaleOp::new::<R, D>(&x.runtime, space, bond, spec, operation, tol)?;
    let mut inputs = vec![payload(x)?];
    if let Some(d) = d {
        inputs.push(payload(d)?);
    }
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(x.published(space.clone(), Tracked { value }))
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
    let op = SpectralScaleOp::sum::<R, D>(&d.runtime, bond, terms, xs.len(), operation, tol)?;
    let mut inputs = xs
        .iter()
        .map(|x| payload(x))
        .collect::<Result<Vec<_>, _>>()?;
    inputs.push(payload(d)?);
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(d.published(bond.clone(), Tracked { value }))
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
    }

    fn same(&self, other: &Self) -> bool {
        self.x.same(&other.x)
            && self.bond.same(&other.bond)
            && self.inputs == other.inputs
            && self.terms == other.terms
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

/// The executor of [`SpectralScaleOp`]: one pass over every sector's
/// blocks, judging or cautioning the checked term's input when one checks.
pub(super) fn execute_spectral_scale(
    op: &SpectralScaleOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let fail = failure(SPECTRAL_SCALE_FAMILY);
    if inputs.len() != op.arity() {
        return Err(tenferro_tensor::Error::invalid_argument(
            SPECTRAL_SCALE_FAMILY,
            "inputs",
            "the blocks, and the spectrum unless the kernel is diag(Re ·)",
        ));
    }
    let (xs, d) = inputs.split_at(op.inputs);
    let d = d.first();
    let check = op
        .terms
        .iter()
        .map(|term| term.spec.check)
        .find(|&check| check != Check::None)
        .unwrap_or(Check::None);
    // A refusal or caution belongs to the session whose derivative call
    // runs; outside one it would be lost, so a checked op does not run.
    let log = match check {
        Check::None => None,
        Check::Cotangent | Check::Tangent => Some(active_log().ok_or_else(|| {
            fail(&"a checked spectral scale runs only inside AdSession::grad, vjp or jvp")
        })?),
    };
    if let Some(spec) = op
        .single()
        .filter(|spec| spec.part == Part::All && !spec.ranked && spec.along() != Along::Both)
    {
        return scale_lines(op, spec, &xs[0], d, log.as_ref());
    }
    if let Some(spec) = op
        .single()
        .filter(|spec| matches!(spec.kernel, Kernel::DiagRe | Kernel::RankDiagRe) && !spec.ranked)
    {
        return diagonal_re(op, spec, &xs[0], d, log.as_ref());
    }
    if let Some(spec) = op.single() {
        return single_entries(op, spec, &xs[0], d, log.as_ref());
    }
    // A sum of terms over several blocks: term by term over each sector's
    // block, accumulated.
    with_dtype!(xs[0].dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let xs = xs
            .iter()
            .map(|x| x.as_slice::<D>())
            .collect::<tenferro_tensor::Result<Vec<_>>>()?;
        let d = d.map(|d| d.as_slice::<D>()).transpose()?;
        let mut out = vec![<D as FactorScalar>::from_complex64(Complex64::ZERO); xs[0].len()];
        // One spectrum buffer for every sector: `Finding` reads it by index.
        let mut values = Vec::new();
        let mut lines: Vec<Vec<f64>> = vec![Vec::new(); op.terms.len()];
        let mut total = Vec::new();
        for &Block {
            coupled,
            start,
            rows,
            cols,
            bond,
            k,
        } in op.x.blocks.iter()
        {
            let blocks: Vec<&[D]> = xs.iter().map(|x| &x[start..start + rows * cols]).collect();
            values.clear();
            if let Some(d) = d {
                values.extend((0..k).map(|i| d[bond + i * (k + 1)].widen_complex().re));
            }
            let mut finding = match check {
                Check::Tangent => Finding::of_tangent(),
                _ => Finding::new(),
            };
            let past: Vec<bool> = values.iter().map(|&v| v < op.tol.rank_atol).collect();
            // The factor of a column (row) kernel depends on the column (row)
            // alone: once per line, not once per entry.
            for (line, term) in lines.iter_mut().zip(op.terms.iter()) {
                let spec = Spectral {
                    ranked: false,
                    ..term.spec
                };
                line.clear();
                match spec.along() {
                    Along::Cols => {
                        line.extend((0..cols).map(|j| spec.factor(&values, (0, j), op.tol)));
                    }
                    Along::Rows => {
                        line.extend((0..rows).map(|i| spec.factor(&values, (i, 0), op.tol)));
                    }
                    Along::Both => {}
                }
            }
            total.clear();
            total.resize(rows * cols, Complex64::ZERO);
            // Term by term, each term's kernel decided once per block.
            for (term, line) in op.terms.iter().zip(&lines) {
                let spec = term.spec;
                if matches!(spec.kernel, Kernel::RankCol) && rows == k
                    || matches!(spec.kernel, Kernel::RankRow) && cols == k
                {
                    continue;
                }
                let part = spec.part;
                let operands: Vec<(&[D], f64)> = term
                    .operands
                    .iter()
                    .map(|&(input, c)| (blocks[input], c))
                    .collect();
                let weighted = |i: usize, j: usize| -> Complex64 {
                    match operands[..] {
                        [(a, c)] => part.of(a, rows, (i, j)) * c,
                        [(a, c), (b, e)] => {
                            part.of(a, rows, (i, j)) * c + part.of(b, rows, (i, j)) * e
                        }
                        _ => operands
                            .iter()
                            .map(|&(a, c)| part.of(a, rows, (i, j)) * c)
                            .sum(),
                    }
                };
                let checked = spec.check == Check::Cotangent;
                if matches!(spec.kernel, Kernel::DiagRe | Kernel::RankDiagRe) {
                    for i in 0..rows.min(cols) {
                        let z = weighted(i, i);
                        if spec.kernel == Kernel::RankDiagRe && past[i] {
                            if checked {
                                finding.gauge_residual = finding.gauge_residual.max(z.norm());
                            }
                            continue;
                        }
                        total[i + i * rows] += Complex64::new(z.re, 0.0);
                    }
                    continue;
                }
                let gap = spec.kernel == Kernel::Diff && spec.check != Check::None;
                for j in 0..cols {
                    if spec.ranked && past[j] {
                        continue;
                    }
                    for i in 0..rows {
                        if spec.ranked && past[i] {
                            continue;
                        }
                        let index = i + j * rows;
                        let z = weighted(i, j);
                        if checked {
                            // A cotangent entry the kernel zeroes past the
                            // rank: the SVD's gauge-dependent part
                            // (`src/pullbacks/svd.jl:34, 61`).
                            let dropped = match spec.kernel {
                                Kernel::InvCol => past[j],
                                Kernel::InvRow => past[i],
                                _ => false,
                            };
                            if dropped {
                                finding.gauge_residual = finding.gauge_residual.max(z.norm());
                            }
                        }
                        let g = if gap {
                            finding.inverse_gap(&values, (i, j), z, op.tol)
                        } else {
                            match spec.along() {
                                Along::Cols => line[j],
                                Along::Rows => line[i],
                                Along::Both => spec.factor(&values, (i, j), op.tol),
                            }
                        };
                        total[index] += z * g;
                    }
                }
            }
            for (slot, value) in out[start..start + rows * cols].iter_mut().zip(&total) {
                *slot = <D as FactorScalar>::from_complex64(*value);
            }
            match (&log, check) {
                (Some(log), Check::Cotangent) => {
                    finding.judge(SPECTRAL_SCALE_FAMILY, op.operation, coupled, op.tol, log)?;
                }
                (Some(log), Check::Tangent) => {
                    finding.caution(op.operation, coupled, op.tol, log);
                }
                _ => {}
            }
        }
        payload_output(out)
    })
}

/// One unweighted term of one block, entry by entry: what a rule's
/// derivative instances and the bond-sized factors run.
fn single_entries(
    op: &SpectralScaleOp,
    spec: Spectral,
    x: &TensorRead<'_>,
    d: Option<&TensorRead<'_>>,
    log: Option<&LogHandle>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let svd_tangent = (spec.kernel, spec.check) == (Kernel::BelowRank, Check::Tangent);
    with_dtype!(x.dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let x = x.as_slice::<D>()?;
        let d = d.map(|d| d.as_slice::<D>()).transpose()?;
        let mut out = vec![<D as FactorScalar>::from_complex64(Complex64::ZERO); x.len()];
        // One spectrum buffer for every sector: `Finding` reads it by index.
        let mut values = Vec::new();
        for &Block {
            coupled,
            start,
            rows,
            cols,
            bond,
            k,
        } in op.x.blocks.iter()
        {
            let block = &x[start..start + rows * cols];
            values.clear();
            if let Some(d) = d {
                values.extend((0..k).map(|i| d[bond + i * (k + 1)].widen_complex().re));
            }
            let mut finding = match spec.check {
                Check::Tangent => Finding::of_tangent(),
                _ => Finding::new(),
            };
            let past = |i: usize| values[i] < op.tol.rank_atol;
            for j in 0..cols {
                for i in 0..rows {
                    if spec.ranked && (past(i) || past(j)) {
                        continue;
                    }
                    let z = spec.part.of(block, rows, (i, j));
                    let value = match (spec.kernel, spec.check) {
                        (Kernel::Diff, Check::Cotangent | Check::Tangent) => {
                            z * finding.inverse_gap(&values, (i, j), z, op.tol)
                        }
                        _ => z * spec.factor(&values, (i, j), op.tol),
                    };
                    if svd_tangent {
                        if spec.factor(&values, (i, j), op.tol) == 0.0 {
                            finding.gauge_residual = finding.gauge_residual.max(z.norm());
                        } else {
                            let h = Part::Hermitian.of(block, rows, (i, j));
                            finding.inverse_gap(&values, (i, j), h, op.tol);
                        }
                    }
                    out[start + i + j * rows] = <D as FactorScalar>::from_complex64(value);
                }
            }
            match (log, spec.check) {
                (Some(log), Check::Cotangent) => {
                    finding.judge(SPECTRAL_SCALE_FAMILY, op.operation, coupled, op.tol, log)?;
                }
                (Some(log), Check::Tangent) => {
                    finding.caution(op.operation, coupled, op.tol, log);
                }
                _ => {}
            }
        }
        payload_output(out)
    })
}

/// `diag(Re X)`, inside the rank for [`Kernel::RankDiagRe`], read from the
/// diagonal alone; the diagonal past the rank by its modulus for the check.
fn diagonal_re(
    op: &SpectralScaleOp,
    spec: Spectral,
    x: &TensorRead<'_>,
    d: Option<&TensorRead<'_>>,
    log: Option<&LogHandle>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    with_dtype!(x.dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let x = x.as_slice::<D>()?;
        let d = d.map(|d| d.as_slice::<D>()).transpose()?;
        let mut out = vec![<D as FactorScalar>::from_complex64(Complex64::ZERO); x.len()];
        for &Block {
            coupled,
            start,
            rows,
            cols,
            bond,
            k,
        } in op.x.blocks.iter()
        {
            let mut finding = Finding::new();
            for i in 0..rows.min(cols) {
                let z = x[start + i + i * rows].widen_complex();
                let past = spec.kernel == Kernel::RankDiagRe
                    && d.is_some_and(|d| {
                        d[bond + i * (k + 1)].widen_complex().re < op.tol.rank_atol
                    });
                if past {
                    finding.gauge_residual = finding.gauge_residual.max(z.norm());
                    continue;
                }
                out[start + i + i * rows] =
                    <D as FactorScalar>::from_complex64(Complex64::new(z.re, 0.0));
            }
            if let (Some(log), Check::Cotangent) = (log, spec.check) {
                finding.judge(SPECTRAL_SCALE_FAMILY, op.operation, coupled, op.tol, log)?;
            }
        }
        payload_output(out)
    })
}

/// A column (row) kernel on all of one block: each column (row) scaled by
/// its factor in the payload's own scalar, the entries the kernel drops past
/// the rank read once for the check. Why apart from the general pass: the
/// block is `U`- or `Vᴴ`-sized, as large as the source, and the general pass
/// widens every entry to complex and walks the terms per entry.
fn scale_lines(
    op: &SpectralScaleOp,
    spec: Spectral,
    x: &TensorRead<'_>,
    d: Option<&TensorRead<'_>>,
    log: Option<&LogHandle>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    with_dtype!(x.dtype(), SPECTRAL_SCALE_FAMILY, |D| {
        let x = x.as_slice::<D>()?;
        let d = d.map(|d| d.as_slice::<D>()).transpose()?;
        let zero = <D as FactorScalar>::from_complex64(Complex64::ZERO);
        let mut out = vec![zero; x.len()];
        let mut values = Vec::new();
        let mut line = Vec::new();
        for &Block {
            coupled,
            start,
            rows,
            cols,
            bond,
            k,
        } in op.x.blocks.iter()
        {
            values.clear();
            if let Some(d) = d {
                values.extend((0..k).map(|i| d[bond + i * (k + 1)].widen_complex().re));
            }
            let silent = match spec.kernel {
                Kernel::RankCol => rows == k,
                Kernel::RankRow => cols == k,
                _ => false,
            };
            let along_cols = spec.along() == Along::Cols;
            line.clear();
            line.extend((0..if along_cols { cols } else { rows }).map(|l| {
                let at = if along_cols { (0, l) } else { (l, 0) };
                let g = if silent {
                    0.0
                } else {
                    spec.factor(&values, at, op.tol)
                };
                <D as FactorScalar>::from_complex64(Complex64::new(g, 0.0))
            }));
            let checked = spec.check == Check::Cotangent;
            let mut finding = Finding::new();
            let block = &x[start..start + rows * cols];
            let target = &mut out[start..start + rows * cols];
            for (j, (column, written)) in block
                .chunks(rows.max(1))
                .zip(target.chunks_mut(rows.max(1)))
                .enumerate()
            {
                if along_cols {
                    let g = line[j];
                    for (slot, value) in written.iter_mut().zip(column) {
                        *slot = *value * g;
                    }
                    if checked && values[j] < op.tol.rank_atol {
                        for value in column {
                            finding.gauge_residual =
                                finding.gauge_residual.max(value.widen_complex().norm());
                        }
                    }
                } else {
                    for ((slot, value), &g) in written.iter_mut().zip(column).zip(&line) {
                        *slot = *value * g;
                    }
                    if checked {
                        for (i, value) in column.iter().enumerate() {
                            if values[i] < op.tol.rank_atol {
                                finding.gauge_residual =
                                    finding.gauge_residual.max(value.widen_complex().norm());
                            }
                        }
                    }
                }
            }
            if let (Some(log), true) = (log, checked) {
                finding.judge(SPECTRAL_SCALE_FAMILY, op.operation, coupled, op.tol, log)?;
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
/// λ_i` (`λ_j` for the column kernels, `λ_i` for the row kernel, whose
/// other term below is absent) and `δΛ = diag(Re δD)` (the op reads only
/// `D`'s real diagonal):
///
/// - tangent: `S(δX) ∘ G + (Z δΛ ∓ δΛ Z) ∘ G'`, the second term written as
///   the next-order op of `C(X) = X δΛ ∓ δΛ X` ([`Spectral::next`]); absent
///   for `diag(Re ·)` and the rank masks, constant in `D`;
/// - transpose toward `X`: the same op on `Δ` ([`Spectral::transposed`]);
/// - transpose toward `D`: with `Y = Δ ∘ G'` (and its part) and `Re⟨Y, X δΛ⟩
///   = Re⟨X† Y, δΛ⟩`, `Re⟨Y, δΛ X⟩ = Re⟨Y X†, δΛ⟩`, it is `diag(Re(X† Y ∓
///   Y X†))` on the bond: MatrixAlgebraKit has no second-order rule to
///   follow, so this is the transpose of the tangent above, read backwards.
///
/// `diag(Re ·)` is linear and self-adjoint, its own transpose.
#[derive(Debug)]
pub(super) struct SpectralScaleRule;

impl SpectralScaleRule {
    /// Emits `C(X) = X δΛ ∓ δΛ X` (`[a, b] = [X, δΛ]`) or its transpose
    /// `X† Y ∓ Y X†` toward `δΛ` (`[a, b] = [X, Y]`), with the terms
    /// [`Spectral::sides`] keeps.
    fn commutator(
        op: &SpectralScaleOp,
        builder: &mut SemanticProgramBuilder,
        [a, b]: [ProgramValue; 2],
        transpose: bool,
    ) -> Result<ProgramValue, SemanticAdError> {
        let mut terms = Vec::new();
        for (slot, (coefficient, product)) in op
            .single()
            .map_or([None, None], Spectral::sides)
            .into_iter()
            .zip(&op.x.products)
            .enumerate()
        {
            let Some(coefficient) = coefficient else {
                continue;
            };
            let product = product
                .as_ref()
                .ok_or_else(|| rule_error("a spectral scale's product with the bond is defined"))?;
            let term = match (slot, transpose) {
                (0, false) => emit(builder, product.clone(), &[a, b])?,
                (0, true) => product.transpose(1, builder, b, a)?,
                (_, false) => emit(builder, product.clone(), &[b, a])?,
                (_, true) => product.transpose(0, builder, b, a)?,
            };
            terms.push((coefficient, term));
        }
        match terms[..] {
            // A lone side's coefficient is one ([`Spectral::sides`]).
            [(_, term)] => Ok(term),
            [(alpha, first), (beta, second)] => {
                let combine = CombineOp {
                    alpha,
                    beta: Some(beta),
                };
                emit(builder, combine, &[first, second])
            }
            _ => Err(rule_error("a spectral scale varies with its spectrum")),
        }
    }
}

/// `c · value`, `value` itself for `c = 1`.
fn scaled(
    builder: &mut SemanticProgramBuilder,
    c: f64,
    value: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    if c == 1.0 {
        return Ok(value);
    }
    let scale = CombineOp {
        alpha: Complex64::new(c, 0.0),
        beta: None,
    };
    emit(builder, scale, &[value])
}

impl SemanticLinearizeRule for SpectralScaleRule {
    fn family_id(&self) -> &'static str {
        SPECTRAL_SCALE_FAMILY
    }

    /// The op is linear in its blocks, so their part is the op itself,
    /// unchecked, on the present tangents; the part toward `D` is each
    /// term's on each of its blocks, weighted by the coefficient.
    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<SpectralScaleOp>(request.op(), SemanticAdRuleRole::Linearize)?;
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
            let mut lambda = None;
            for term in op.terms.iter().filter(|term| term.spec.varies()) {
                let single = op.with(term.spec);
                let lambda = match lambda {
                    Some(lambda) => lambda,
                    None => *lambda.insert(emit(builder, op.diag_re_on_bond(), &[dd])?),
                };
                for &(input, c) in &term.operands {
                    let x = Self::commutator(&single, builder, [primal[input], lambda], false)?;
                    let next = emit(builder, single.with(term.spec.next()?), &[x, d])?;
                    terms.push(scaled(builder, c, next)?);
                }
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
        let op =
            rule_payload::<SpectralScaleOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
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
            for term in op.terms.iter().filter(|term| term.spec.varies()) {
                let single = op.with(term.spec);
                let y = emit(
                    builder,
                    single.with(term.spec.next()?.transposed()),
                    &[delta, d],
                )?;
                for &(input, c) in &term.operands {
                    let x = request.primal_input_value(input)?;
                    let c_term = Self::commutator(&single, builder, [x, y], true)?;
                    let diagonal = emit(builder, op.diag_re_on_bond(), &[c_term])?;
                    terms.push(scaled(builder, c, diagonal)?);
                }
            }
            result[op.inputs] = sum(builder, terms)?;
        }
        Ok(result.into_boxed_slice())
    }
}
