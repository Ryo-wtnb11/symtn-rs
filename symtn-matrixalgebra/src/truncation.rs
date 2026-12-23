//! Spectrum truncation policies for the fusion-tensor factorizations.
//!
//! Design (informed by MatrixAlgebraKit's `TruncationStrategy`, but
//! intentionally narrower): every policy here is a magnitude rule over
//! per-sector spectra of non-negative magnitudes in the factorization's
//! stored order, which need not be descending (`eigh` publishes ascending
//! signed eigenvalues, `eig` an arbitrary order). A decision is TensorKit's
//! `findtruncated` kept set: a per-sector mask over the stored positions,
//! computed host-side as a pure scalar computation. Arbitrary filters and
//! signed eigenvalue windows are not policies here; `by = abs, rev = true` is
//! fixed.
//!
//! All budgets are weighted by the coupled sector's quantum dimension: one
//! kept value of an SU(2) spin-j sector consumes `2j + 1` of a rank budget
//! and contributes `(2j + 1) * value^2` to the 2-norm.
//!
//! An exact tie between sectors goes to the sector TensorKit's `isless`
//! puts first: [`Truncation::rank`] keeps it first and
//! [`Truncation::relative_error`] discards it first, as TensorKit's stable
//! `sortperm` over its sorted `SectorVector` does. The order comes from the
//! provider's `sector_order_key`; `docs/sector_id_compatibility.md` records it
//! for every built-in provider.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;

use symtn_core::{RuleIdentity, SectorId, SectorOrderKey};

/// A fixed per-sector rank, TensorKit 0.17.0 (cfaa073) `TruncationSpace`
/// (`src/factorizations/truncation.jl:261-269`).
///
/// TensorKit reads the target rank of coupled sector `c` as
/// `dim(strategy.space, c)` — the *reduced* (per-sector degeneracy) dimension
/// of a target space — and then applies a plain `truncrank` inside that block:
/// the `dim(strategy.space, c)` largest magnitudes of the sector.
///
/// Build one from a space via `GradedSpace::truncspace` rather than by hand:
/// the sector keys are the engine's opaque
/// [`SectorId`]s, so the space that produced them is the only honest source,
/// and the [`RuleIdentity`] recorded alongside is what lets the factorization
/// reject a profile built against a different fusion rule.
#[derive(Clone, Debug, PartialEq)]
pub struct TruncationSpace {
    rule: RuleIdentity,
    ranks: BTreeMap<SectorId, usize>,
}

impl TruncationSpace {
    /// Builds a profile from a rule identity and its `(sector, rank)` pairs.
    ///
    /// Intended for the facade adapters, which take both from one space. A
    /// sector missing from `ranks` is truncated away entirely (rank zero),
    /// matching TensorKit: `dim(V, c)` of an absent sector is zero.
    pub fn new(rule: RuleIdentity, ranks: impl IntoIterator<Item = (SectorId, usize)>) -> Self {
        Self {
            rule,
            ranks: ranks.into_iter().collect(),
        }
    }

    /// The fusion rule this profile's sector ids belong to.
    pub fn rule(&self) -> &RuleIdentity {
        &self.rule
    }

    /// The requested rank of a coupled sector; `0` when the sector is absent.
    pub fn rank(&self, sector: SectorId) -> usize {
        self.ranks.get(&sector).copied().unwrap_or(0)
    }
}

/// Truncation policy over per-sector spectra of magnitudes in stored order.
///
/// Ordering policies ([`Truncation::rank`], [`Truncation::relative_error`],
/// [`Truncation::space`]) follow TensorKit's flat stable `sortperm` over its
/// `SectorVector`: the keep order is `|v|` descending, then sector order, then
/// position ascending; the discard order is `|v|` ascending, then sector
/// order, then position ascending. So at an exact tie within a sector,
/// `rank` keeps the earlier position and `relative_error` discards the
/// earlier position.
///
/// # Tolerances and the payload's precision
///
/// Every tolerance here is `f64` and every spectrum reaching a decision is
/// `f64`, at *every* payload dtype: the dense spectrum readback
/// widens a single-precision spectrum rather than recomputing it. The `f64`
/// type therefore says nothing about how accurate the values are. A spectrum
/// produced by an `f32`/`Complex32` factorization carries a relative error of
/// order `f32::EPSILON` times the block's condition number, so a cutoff chosen
/// at `f64` scale keeps that noise, and two values closer together than that
/// noise are not ordered reliably.
///
/// Every policy here keeps its postcondition against the spectrum it was
/// handed — a kept value is at or above that run's threshold, the reported
/// error is the weighted 2-norm of what that run discarded — at every payload
/// dtype. Comparing two *runs* is what single precision can break, and by how
/// much depends on the policy: [`Truncation::rank`] at a tie swaps two
/// interchangeable states, so the kept count and the discarded weight survive;
/// [`Truncation::relative_cutoff`] and [`Truncation::relative_error`] have a
/// boundary, and a value within noise of the threshold, or a tail whose
/// cumulative weight is within noise of the budget, is kept by one run and
/// dropped by the other — a whole state's difference in both the count and the
/// weight. MatrixAlgebraKit scales its own default with the element type
/// (`src/common/defaults.jl` `defaulttol(x) = eps(real(float(one(eltype(x)))))^(2/3)`);
/// symtn has no defaults, so the scaling is the caller's.
#[derive(Clone, Debug, PartialEq)]
pub struct Truncation(Policy);

/// The forms a [`Truncation`] takes. Private so that a policy is only ever
/// built by the builders and checked once, by the operation that uses it
/// (`validate_truncation`), rather than at each construction site.
#[derive(Clone, Debug, PartialEq)]
enum Policy {
    Full,
    Rank(usize),
    Tolerance { atol: f64, rtol: f64 },
    ToleranceInf { atol: f64, rtol: f64 },
    ToleranceBelow { atol: f64, rtol: f64 },
    DiscardWeight { rtol: f64 },
    RankSmallest(usize),
    RankMaxWeight { rank: usize, rtol: f64 },
    Space(TruncationSpace),
    All(Vec<Policy>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TruncationError {
    InvalidPolicy {
        message: &'static str,
    },
    InvalidSpectrum {
        message: &'static str,
    },
    /// A [`Truncation::space`] profile was built against a different fusion
    /// rule than the tensor being factorized, so its [`SectorId`] keys name
    /// different sectors than the spectra do.
    RuleMismatch,
}

impl fmt::Display for TruncationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy { message } => write!(f, "invalid truncation policy: {message}"),
            Self::InvalidSpectrum { message } => {
                write!(f, "invalid truncation spectrum: {message}")
            }
            Self::RuleMismatch => write!(
                f,
                "truncation space profile was built for a different fusion rule"
            ),
        }
    }
}

impl std::error::Error for TruncationError {}

impl From<TruncationError> for symtn_tensors::OperationError {
    fn from(error: TruncationError) -> Self {
        Self::InvalidArgument {
            // Policy and spectrum details already have the required static lifetime.
            message: match error {
                TruncationError::RuleMismatch => {
                    "truncation space profile was built for a different fusion rule"
                }
                TruncationError::InvalidPolicy { message }
                | TruncationError::InvalidSpectrum { message } => message,
            },
        }
    }
}

/// Builders. They do not check their arguments: the operation that takes the
/// policy (`find_truncated`, every `*_trunc`) rejects a non-finite or
/// out-of-range tolerance with [`TruncationError::InvalidPolicy`], as
/// MatrixAlgebraKit's `trunctol`/`truncerror` construct unchecked
/// (`src/interface/truncation.jl`).
impl Truncation {
    /// Keep everything (TensorKit `notrunc`).
    pub fn full() -> Self {
        Self(Policy::Full)
    }

    /// Keep the largest values while the quantum-dimension-weighted total
    /// dimension stays at or below `rank`.
    pub fn rank(rank: usize) -> Self {
        Self(Policy::Rank(rank))
    }

    /// Discard values below the absolute cutoff `atol`.
    ///
    /// The operation rejects an `atol` that is negative or not finite.
    pub fn absolute_cutoff(atol: f64) -> Self {
        Self(Policy::Tolerance { atol, rtol: 0.0 })
    }

    /// Discard values below `rtol` times the weighted 2-norm of the full
    /// spectrum.
    ///
    /// The operation rejects an `rtol` that is negative or not finite.
    pub fn relative_cutoff(rtol: f64) -> Self {
        Self(Policy::Tolerance { atol: 0.0, rtol })
    }

    /// Keep values at or below `max(atol, rtol * norm)`, `norm` the weighted
    /// 2-norm (MatrixAlgebraKit `trunctol(; atol, rtol, keep_below = true)`):
    /// the complement side of [`Self::absolute_cutoff`] and
    /// [`Self::relative_cutoff`] with the threshold itself kept.
    ///
    /// Why one constructor for both tolerances, unlike
    /// [`Self::absolute_cutoff`]/[`Self::relative_cutoff`]: kept-below sets
    /// combine by union under `max`, and [`Self::and`] intersects.
    ///
    /// With [`Self::rank_smallest`] this is MatrixAlgebraKit's
    /// `null_truncation_strategy(; atol, rtol, maxnullity)`
    /// (`src/interface/truncation.jl`), the selection of a rank-revealing
    /// null space over a full SVD's spectrum padded with its rectangular
    /// zeros (TensorKit `src/factorizations/truncation.jl`
    /// `MAK.truncate(::typeof(left_null!), ...)`). MatrixAlgebraKit's default
    /// for that use is `rtol = eps(real(T))^(2/3)` (`defaulttol`).
    ///
    /// The operation rejects an `atol` or `rtol` that is negative or not
    /// finite.
    pub fn below(atol: f64, rtol: f64) -> Self {
        Self(Policy::ToleranceBelow { atol, rtol })
    }

    /// Keep the smallest values while the quantum-dimension-weighted total
    /// dimension stays at or below `rank`: MatrixAlgebraKit
    /// `truncrank(rank; rev = false)`, [`Self::rank`] in the discard order.
    pub fn rank_smallest(rank: usize) -> Self {
        Self(Policy::RankSmallest(rank))
    }

    /// Keep, in every coupled sector `c`, the `r_c` largest magnitudes, with
    /// the counts chosen to maximise the quantum-dimension-weighted retained
    /// weight `Σ_c d_c Σ_{k ≤ r_c} σ_{c,k}²` subject to the same budget as
    /// [`Self::rank`], `Σ_c d_c r_c ≤ rank`: the Eckart–Young optimum
    /// under the symmetry constraint, a multiple-choice knapsack.
    ///
    /// A symtn extension: TensorKit has only the greedy `truncrank`
    /// ([`Self::rank`]), which stops at the first value whose `d_c`
    /// overflows the budget. Both keep the same set when every `d_c` is
    /// equal; otherwise, with `rtol = 0`, this policy's retained weight is
    /// never smaller, and is larger when a large-`d_c` multiplet outweighs
    /// the smaller-`d_c` values `rank` keeps first (budget 5 over
    /// `d = 1, σ = 1.0`, `d = 5, σ = 0.9` keeps only the `d = 5` value:
    /// weight 4.05 against `rank`'s 1.0). The budget test is the `f64`
    /// comparison `Σ_j d_j k_j ≤ bound` of per-dimension products, `k_j` the
    /// values kept at the `j`-th distinct dimension; "never smaller" assumes
    /// it agrees with `rank`'s running sum in flat order, which it does
    /// exactly for integer dimensions. With `rtol > 0` the floors are
    /// `(1 - rtol)` times the optimum and the weight of the greedy solution
    /// described below, which breaks exact ties between values of different
    /// dimensions in dimension order and so can retain less than `rank` when
    /// such ties exist.
    ///
    /// Ties: the values of one quantum dimension are taken in their merged
    /// keep order, an exact tie going to the earlier sector as in `rank`.
    /// Among optima of exactly equal computed weight, the per-dimension
    /// counts are the lexicographically largest, dimensions ordered by their
    /// first sector that offers a value. Weights are
    /// compared as computed `f64` sums of the spectrum rescaled by the power
    /// of two at or below its maximum, so the decision is invariant under a
    /// power-of-two rescaling and never overflows; two count vectors whose
    /// exact weights differ by less than that rounding are not ordered
    /// reliably.
    ///
    /// `rtol` trades exactness for a bounded cost: the retained weight is at
    /// least `(1 - rtol)` times the exact optimum under the same `f64`
    /// budget test (up to the rounding above). It is relative to the
    /// *retained* weight, not to the discarded one: the discarded weight can
    /// grow by up to `rtol` times the retained optimum. At every `rtol` the
    /// result also retains at least the weight of the greedy solution that
    /// walks the values by magnitude and skips what does not fit.
    ///
    /// `rtol = 0` is exact, and exact mode can take time and memory
    /// exponential in the number `D` of distinct non-integer dimensions on a
    /// flat or near-flat spectrum (the knapsack is then a subset sum over
    /// irrational weights). For `rtol > 0` the cost grows like `D / rtol`:
    /// on a flat spectrum over ten irrational dimensions, `rtol = 1e-3`
    /// retains within about `1e-5` of the optimum in tens of milliseconds,
    /// while `rtol = 1e-6` takes seconds. Integer dimensions stay bounded by
    /// `rank + 1` states per dimension at every `rtol`, and with a single
    /// dimension the result is `rank`'s at every `rtol`. The cross-dimension
    /// tie rule above is that of `rtol = 0`.
    ///
    /// The operation rejects an `rtol` outside `[0, 1)`.
    pub fn rank_max_weight(rank: usize, rtol: f64) -> Self {
        Self(Policy::RankMaxWeight { rank, rtol })
    }

    /// Discard values below `rtol` times the largest value, the unweighted
    /// maximum. This matches TensorKit `trunctol(..., p=Inf)`.
    ///
    /// The operation rejects an `rtol` that is negative or not finite.
    pub fn relative_inf_cutoff(rtol: f64) -> Self {
        Self(Policy::ToleranceInf { atol: 0.0, rtol })
    }

    /// Discard the smallest values while the weighted 2-norm of everything
    /// discarded stays at or below `rtol` times the weighted 2-norm of the
    /// full spectrum: `error <= rtol * norm` up to a rounding slack of
    /// `(n + 5) * f64::EPSILON` relative to the budget (`n` the total number
    /// of values).
    ///
    /// A state whose discard meets the budget exactly, up to that rounding,
    /// is discarded (TensorKit `SectorVector` `TruncationByError`, which
    /// breaks on `> budget`; MatrixAlgebraKit's strict `>=` would keep it).
    /// `rtol = 0` therefore discards exactly the zero values and nothing
    /// else.
    ///
    /// The operation rejects an `rtol` that is negative or not finite.
    pub fn relative_error(rtol: f64) -> Self {
        Self(Policy::DiscardWeight { rtol })
    }

    /// Keep, in every coupled sector, the number of largest magnitudes that
    /// `profile` names, clamped to what the spectrum offers (TensorKit
    /// `truncspace`).
    ///
    /// Deviation: the kept states stay in stored order. TensorKit returns
    /// `sortperm(d; by=abs, rev=true)[1:k]` here and so also permutes the kept
    /// columns into magnitude order; a mask names the same set without an
    /// order. TensorKit is itself not uniform here: its `truncrank`, and
    /// `truncspace & truncrank`, return a mask in stored order. For a
    /// descending (SVD) spectrum both are the leading `k` states.
    pub fn space(profile: TruncationSpace) -> Self {
        Self(Policy::Space(profile))
    }

    /// Intersects two policies: keep a value only if both keep it, the
    /// per-sector intersection of the kept sets.
    pub fn and(self, other: Truncation) -> Self {
        Self(match (self.0, other.0) {
            (Policy::Full, other) => other,
            (this, Policy::Full) => this,
            (Policy::All(mut components), Policy::All(others)) => {
                components.extend(others);
                Policy::All(components)
            }
            (Policy::All(mut components), other) => {
                components.push(other);
                Policy::All(components)
            }
            (this, Policy::All(mut components)) => {
                components.insert(0, this);
                Policy::All(components)
            }
            (this, other) => Policy::All(vec![this, other]),
        })
    }
}

/// One coupled sector's spectrum offered to the selection: its identity, its
/// quantum dimension and its non-negative magnitudes, in the order the
/// factorization stored them.
///
/// `sector` is only read by [`Truncation::space`], the one policy whose
/// decision is per-sector rather than magnitude-driven; every other policy
/// stays identity-blind.
#[derive(Clone, Copy, Debug)]
pub struct WeightedSpectrum<'a> {
    pub sector: SectorId,
    pub weight: f64,
    pub values: &'a [f64],
}

/// The outcome of a truncation decision: per sector, a mask over its stored
/// values (`kept[i][j]`: whether `spectra[i].values[j]` is kept, TensorKit's
/// `SectorVector{Bool}`), and the weighted 2-norm of everything discarded.
///
/// One `Vec<bool>` per sector rather than a flat mask plus offsets: the
/// caller turns each sector's mask into that sector's kept positions, and
/// the per-sector shape makes the pairing with `spectra` the indexing itself.
#[derive(Clone, Debug, PartialEq)]
pub struct TruncationDecision {
    pub kept: Vec<Vec<bool>>,
    pub error: f64,
}

/// Selects the kept positions per sector for `truncation` over `spectra`.
///
/// Host-side scalar computation by design: spectra are small compared to the
/// tensors, so the decision never needs to touch device data.
///
/// `rule` is the fusion rule the caller's [`WeightedSpectrum::sector`] ids
/// belong to. It is checked against every [`Truncation::space`] profile in
/// `truncation` *before* any selection runs, so a profile built from another
/// rule's space is rejected rather than silently reading its sector ids as
/// this rule's — which would truncate to rank zero at random.
///
/// Why the rule is a parameter rather than a check each factorization makes
/// for itself: this is the single seam every truncated factorization already
/// routes through, so putting the guard here is the one place a future caller
/// cannot forget it.
///
/// # Errors
///
/// [`TruncationError::RuleMismatch`] for a foreign profile,
/// [`TruncationError::InvalidPolicy`] for a policy with a non-finite or
/// negative tolerance, [`TruncationError::InvalidSpectrum`] for spectra that
/// are not finite and non-negative, or that repeat a sector.
///
/// # Complexity
///
/// For `K` values in `G` sectors: `O(K)` to validate and for the error, plus
/// per sector its positions in keep or discard order for the ordering
/// policies — `O(n_c)` when the sector is monotone in magnitude in either
/// direction, ties included (any SVD spectrum), `O(n_c log n_c)` otherwise
/// — then `O(G + k log G)` to merge `k` kept (`Rank`, `RankSmallest`) or
/// discarded (`DiscardWeight`) candidates. The threshold policies
/// (`Tolerance`, `ToleranceInf`, `ToleranceBelow`) are one norm and one pass,
/// `O(K)`. `RankMaxWeight` with bound `B` sorts the same keep orders, merges
/// the values of each of the `D` distinct quantum dimensions in
/// `O(K log K)`, then runs a DP over the dimensions whose layers hold at
/// most `B + 1` states when every dimension is an integer (`O(B K)` time
/// over all layers at worst), and `O(D log(W_max / W_min) / rtol)` states for
/// `rtol > 0` (`W` the retained weights, their ratio at most `2^1076 B`);
/// exact mode (`rtol = 0`) with non-integer dimensions can hold a number
/// of states exponential in `D`.
///
/// The decision does not depend on the order of `spectra`: it is taken in
/// ascending `order_key(sector)` order and `kept` is reported in the
/// caller's order. That order breaks exact cross-sector ties: the earlier
/// sector is kept first by [`Truncation::rank`] and discarded first by
/// [`Truncation::relative_error`], as TensorKit's stable `sortperm` over its
/// `SectorVector` does. Callers pass the rule's
/// [`FusionRule::sector_order_key`](symtn_core::FusionRule::sector_order_key),
/// so a tie keeps the sector TensorKit keeps.
pub fn select_truncation(
    spectra: &[WeightedSpectrum<'_>],
    truncation: &Truncation,
    rule: &RuleIdentity,
    order_key: impl Fn(SectorId) -> SectorOrderKey,
) -> Result<TruncationDecision, TruncationError> {
    let truncation = &truncation.0;
    validate_rule(truncation, rule)?;
    validate_truncation(truncation)?;
    validate_spectra(spectra)?;
    // Cross-sector ties go to the earlier slice position and the norms sum in
    // slice order, so the slice is put in TensorKit's sector order first.
    // Why sort instead of rejecting: the id-ordered typed facade
    // legitimately feeds other orders, and the O(G log G) permutation
    // of G slice headers, one key per sector, is spectrum-free work. The
    // `SectorId` after the key only makes the order total for a provider
    // whose keys break the distinctness contract.
    let key = |spectrum: &WeightedSpectrum<'_>| (order_key(spectrum.sector), spectrum.sector);
    if spectra.windows(2).all(|pair| key(&pair[0]) < key(&pair[1])) {
        return Ok(decide(spectra, truncation));
    }
    let mut order: Vec<usize> = (0..spectra.len()).collect();
    order.sort_by_cached_key(|&index| key(&spectra[index]));
    if order
        .windows(2)
        .any(|pair| spectra[pair[0]].sector == spectra[pair[1]].sector)
    {
        return Err(TruncationError::InvalidSpectrum {
            message: "each sector may carry only one spectrum",
        });
    }
    let sorted: Vec<WeightedSpectrum<'_>> = order.iter().map(|&index| spectra[index]).collect();
    let ascending = decide(&sorted, truncation);
    let mut kept = vec![Vec::new(); spectra.len()];
    for (&index, mask) in order.iter().zip(ascending.kept) {
        kept[index] = mask;
    }
    Ok(TruncationDecision {
        kept,
        error: ascending.error,
    })
}

fn decide(spectra: &[WeightedSpectrum<'_>], truncation: &Policy) -> TruncationDecision {
    let kept = kept_masks(spectra, truncation);
    let error = discarded_norm(spectra, &kept);
    TruncationDecision { kept, error }
}

/// Rejects every [`Truncation::space`] profile in `truncation` that was built
/// against a rule other than `rule`. Recurses through [`Truncation::and`]
/// because [`Truncation::and`] can bury a profile inside a composite.
fn validate_rule(truncation: &Policy, rule: &RuleIdentity) -> Result<(), TruncationError> {
    match truncation {
        Policy::Space(profile) => {
            if profile.rule == *rule {
                Ok(())
            } else {
                Err(TruncationError::RuleMismatch)
            }
        }
        Policy::All(components) => components
            .iter()
            .try_for_each(|component| validate_rule(component, rule)),
        _ => Ok(()),
    }
}

fn validate_nonnegative_finite(value: f64, message: &'static str) -> Result<(), TruncationError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(TruncationError::InvalidPolicy { message })
    }
}

fn validate_max_weight_rtol(rtol: f64) -> Result<(), TruncationError> {
    if (0.0..1.0).contains(&rtol) {
        Ok(())
    } else {
        Err(TruncationError::InvalidPolicy {
            message: "rank-max-weight tolerance must be in [0, 1)",
        })
    }
}

fn validate_truncation(truncation: &Policy) -> Result<(), TruncationError> {
    match truncation {
        // A `Space` profile carries only `usize` ranks and a rule identity;
        // the rule is checked by `validate_rule` and there is no numeric
        // domain left to reject here.
        Policy::Full | Policy::Rank(_) | Policy::RankSmallest(_) | Policy::Space(_) => Ok(()),
        Policy::ToleranceBelow { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "keep-below absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "keep-below relative cutoff must be finite and non-negative",
            )
        }
        Policy::Tolerance { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "tolerance absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "tolerance relative cutoff must be finite and non-negative",
            )
        }
        Policy::ToleranceInf { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "infinity-norm absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "infinity-norm relative cutoff must be finite and non-negative",
            )
        }
        Policy::RankMaxWeight { rtol, .. } => validate_max_weight_rtol(*rtol),
        Policy::DiscardWeight { rtol } => validate_nonnegative_finite(
            *rtol,
            "discard-weight tolerance must be finite and non-negative",
        ),
        Policy::All(components) => {
            for component in components {
                validate_truncation(component)?;
            }
            Ok(())
        }
    }
}

fn validate_spectra(spectra: &[WeightedSpectrum<'_>]) -> Result<(), TruncationError> {
    for spectrum in spectra {
        if !spectrum.weight.is_finite() || spectrum.weight <= 0.0 {
            return Err(TruncationError::InvalidSpectrum {
                message: "sector weight must be finite and positive",
            });
        }
        for &value in spectrum.values {
            if !value.is_finite() || value < 0.0 {
                return Err(TruncationError::InvalidSpectrum {
                    message: "spectrum values must be finite and non-negative",
                });
            }
        }
    }
    Ok(())
}

fn kept_masks(spectra: &[WeightedSpectrum<'_>], truncation: &Policy) -> Vec<Vec<bool>> {
    match truncation {
        Policy::Full => uniform_masks(spectra, true),
        // TensorKit 0.17.0 (cfaa073) `findtruncated(::SectorVector, ::TruncationByOrder)`
        // (`truncation.jl:171-203`): walk the flat keep order and mark until the
        // running `dim(c)` sum overflows. Here each sector's keep order is
        // merged by a heap whose head ties go to the lower sector, which is
        // the same flat order.
        Policy::Rank(rank) => rank_masks(spectra, *rank, KEEP),
        // The same walk in TensorKit's `rev = false` order.
        Policy::RankSmallest(rank) => rank_masks(spectra, *rank, DISCARD),
        Policy::RankMaxWeight { rank, rtol } => max_weight_masks(spectra, *rank, *rtol),
        // MatrixAlgebraKit `findtruncated(::AbstractVector, ::TruncationByValue)`
        // is `findall(>=(atol) ∘ abs, d)`: a filter, whatever the order.
        Policy::Tolerance { atol, rtol } => {
            threshold_masks(spectra, atol.max(rtol * full_norm(spectra)))
        }
        Policy::ToleranceInf { atol, rtol } => {
            threshold_masks(spectra, atol.max(rtol * full_norm_inf(spectra)))
        }
        // MatrixAlgebraKit's `keep_below` filter is `≤(atol)`.
        Policy::ToleranceBelow { atol, rtol } => {
            let threshold = atol.max(rtol * full_norm(spectra));
            spectra
                .iter()
                .map(|spectrum| {
                    spectrum
                        .values
                        .iter()
                        .map(|&value| value <= threshold)
                        .collect()
                })
                .collect()
        }
        // TensorKit 0.17.0 (cfaa073) `findtruncated(::SectorVector, ::TruncationByError)`
        // (`truncation.jl:227-256`): ascending raw magnitude in the flat stable
        // `sortperm` (equal values: lower sector, then lower position, go
        // first), weight only in the squared error, stop at the first
        // candidate that overflows. The budget is `(rtol * norm)^2` as in
        // MatrixAlgebraKit `_truncerr_impl`, not TensorKit's
        // `rtol^p * norm(values, p)` (`truncation.jl:230`), so that
        // `relative_error(rtol)` means `error <= rtol * norm` literally.
        //
        // Each sector's discard order is merged by a call-local min-heap on
        // (value asc, sector asc): O(G + D log G) selection after the
        // per-sector sorts, with O(G) heap workspace instead of rescanning G
        // sectors per discard (O(D * G)).
        Policy::DiscardWeight { rtol } => {
            let norm = full_norm(spectra);
            let bound = rtol * norm;
            let budget = bound * bound;
            let values: usize = spectra.iter().map(|spectrum| spectrum.values.len()).sum();
            let slack = 1.0 + (values + 5) as f64 * f64::EPSILON;
            // In range, the plain unscaled comparison. Out of range,
            // `BudgetUnits` compares in exact power-of-two units
            // instead: unscaled, `budget` or `limit` is `Inf` near 1e154
            // (`Inf > Inf` never stops the scan, so everything is discarded),
            // and `budget` is `0` or `rtol * norm` rounds to the subnormal
            // grid near 1e-162 (a value whose square underflows, or one within
            // that rounding of the bound, is discarded). An infinite `bound`
            // needs `rtol > 1`, so discarding everything is the right answer
            // and stays unscaled.
            let in_range = bound.is_infinite()
                || (budget >= <f64 as NormReal>::UNSCALED_POWER_SUM_MIN
                    && (budget * slack).is_finite());
            let units = (!in_range).then(|| BudgetUnits::new(*rtol, norm));
            let budget = units.map_or(budget, |units| units.budget);
            // Slack for the rounding of the two quantities compared, both of
            // order `budget` (`u = eps / 2`, `n` values, Higham gamma bounds
            // in this exact evaluation order):
            // - `discarded`: each term `(w * v) * v` rounds twice, then at
            //   most `n - 1` sequential additions: `(n + 1)u`.
            // - `norm^2`: `v * v`, the per-sector sum, `weight *` and the sum
            //   over sectors: `(n + 1)u`. `budget = (rtol * sqrt(.))^2`
            //   squares the sqrt and the `rtol *` roundings (`4u`) and rounds
            //   once more: `(n + 6)u`.
            // - `limit = budget * (1 + k eps)`: the factor is exact, the
            //   product rounds once: `u`.
            // Total `(2n + 8)u = (n + 4) eps` to first order; `n + 5` leaves
            // one eps for the second-order terms.
            //
            // Relative to `budget`, so a power-of-two rescaling cannot move a
            // decision; any other rescaling can move one only for a tail
            // whose exact weight lies within about this slack of the budget.
            // An absolute slack such as `1e-15` would swamp tiny spectra and
            // vanish for large ones. `f64::EPSILON` because every quantity here is
            // `f64` at every payload dtype (see the type-level docs).
            //
            // MatrixAlgebraKit `_truncerr_impl` uses no slack and a strict
            // `>=` break; TensorKit's `SectorVector` `TruncationByError`
            // discards while the running error is `<= budget`, which this
            // keeps, so a budget met exactly up to rounding discards that
            // state.
            let limit = budget * slack;
            let orders = ordered_positions(spectra, DISCARD);
            let mut kept = uniform_masks(spectra, true);
            let mut tails: BinaryHeap<TailCandidate> = orders
                .iter()
                .enumerate()
                .filter_map(|(sector, order)| {
                    order.first().map(|&position| TailCandidate {
                        value: spectra[sector].values[position],
                        sector,
                        cursor: 0,
                    })
                })
                .collect();
            let mut discarded = 0.0;
            while let Some(TailCandidate {
                value,
                sector,
                cursor,
            }) = tails.pop()
            {
                let weight = spectra[sector].weight;
                let next = discarded
                    + match units {
                        None => weight * value * value,
                        Some(units) => {
                            let value = units.scaled(value);
                            weight * value * value
                        }
                    };
                if next > limit {
                    break;
                }
                discarded = next;
                kept[sector][orders[sector][cursor]] = false;
                if let Some(&position) = orders[sector].get(cursor + 1) {
                    tails.push(TailCandidate {
                        value: spectra[sector].values[position],
                        sector,
                        cursor: cursor + 1,
                    });
                }
            }
            kept
        }
        // TensorKit 0.17.0 (cfaa073) `findtruncated(values, ::TruncationSpace)`
        // (`truncation.jl:261-265`): a plain `truncrank(dim(space, c))` inside
        // each block, i.e. the first `dim(space, c)` entries of the block's
        // keep order. Absent sector -> rank zero (TK's `dim(V, c)` is zero
        // there); clamped to what the spectrum actually offers, since asking
        // for more than exists is not an error there either. TensorKit returns
        // those positions in magnitude order and so also permutes the kept
        // columns; a mask cannot, and keeps them in stored order (see
        // `Policy::Space`).
        Policy::Space(profile) => spectra
            .iter()
            .map(|spectrum| {
                let mut mask = vec![false; spectrum.values.len()];
                let rank = profile.rank(spectrum.sector);
                for &position in sector_order(spectrum.values, KEEP).iter().take(rank) {
                    mask[position] = true;
                }
                mask
            })
            .collect(),
        // MatrixAlgebraKit `_ind_intersect`: per-sector set intersection.
        Policy::All(components) => {
            let mut kept = uniform_masks(spectra, true);
            for component in components {
                for (mask, other) in kept.iter_mut().zip(kept_masks(spectra, component)) {
                    for (slot, keep) in mask.iter_mut().zip(other) {
                        *slot &= keep;
                    }
                }
            }
            kept
        }
    }
}

/// TensorKit 0.17.0 (cfaa073) `findtruncated(::SectorVector, ::TruncationByOrder)`
/// (`truncation.jl:171-203`): walk the flat order (`KEEP`: `rev = true`,
/// `DISCARD`: `rev = false`) and mark until the running `dim(c)` sum
/// overflows. Each sector's order is merged by a heap whose head ties go to
/// the lower sector, which is the same flat order.
fn rank_masks(spectra: &[WeightedSpectrum<'_>], rank: usize, direction: bool) -> Vec<Vec<bool>> {
    let orders = ordered_positions(spectra, direction);
    // The heap pops the largest key, so the discard order negates it.
    let key = |value: f64| if direction == KEEP { value } else { -value };
    let mut kept = uniform_masks(spectra, false);
    let mut heap: BinaryHeap<DescendingCandidate> = orders
        .iter()
        .enumerate()
        .filter_map(|(sector, order)| {
            order.first().map(|&position| DescendingCandidate {
                value: key(spectra[sector].values[position]),
                sector,
                cursor: 0,
            })
        })
        .collect();
    let mut used = 0.0;
    let budget = rank as f64;
    while let Some(DescendingCandidate { sector, cursor, .. }) = heap.pop() {
        let weight = spectra[sector].weight;
        // TensorKit `totaldim > howmany && break` compares the running
        // `dim(c)` sum with no slack. The weights are exact `dim(c)`,
        // so a tolerance here would only admit a state TensorKit rejects.
        if used + weight > budget {
            break;
        }
        used += weight;
        kept[sector][orders[sector][cursor]] = true;
        if let Some(&position) = orders[sector].get(cursor + 1) {
            heap.push(DescendingCandidate {
                value: key(spectra[sector].values[position]),
                sector,
                cursor: cursor + 1,
            });
        }
    }
    kept
}

/// [`Truncation::rank_max_weight`]: per sector the prefix of its keep order
/// (ties by position, as for `Rank`) whose length the exact multiple-choice
/// knapsack picks; `B = rank`, `K` values, `G` sectors, `D` distinct
/// quantum dimensions.
///
/// Each sector's cap is `min(n_c, ⌊B / d_c⌋)`, the most it could keep alone;
/// when the caps fit together they are the answer (this covers "keep
/// everything"). Otherwise [`max_weight_counts`] solves the knapsack.
fn max_weight_masks(spectra: &[WeightedSpectrum<'_>], rank: usize, rtol: f64) -> Vec<Vec<bool>> {
    let budget = rank as f64;
    let orders = ordered_positions(spectra, KEEP);
    let caps: Vec<usize> = spectra
        .iter()
        .map(|spectrum| fitting(spectrum.weight, spectrum.values.len(), 0.0, budget))
        .collect();
    let capped = spectra
        .iter()
        .zip(&caps)
        .fold(0.0, |total, (spectrum, &cap)| {
            total + spectrum.weight * cap as f64
        });
    let counts = if capped <= budget {
        caps
    } else {
        max_weight_counts(spectra, &orders, &caps, budget, rtol)
    };
    spectra
        .iter()
        .zip(&orders)
        .zip(counts)
        .map(|((spectrum, order), count)| {
            let mut mask = vec![false; spectrum.values.len()];
            for &position in &order[..count] {
                mask[position] = true;
            }
            mask
        })
        .collect()
}

/// The largest `k <= len` with `used + weight * k <= budget` as compared in
/// `f64`, the same comparison every feasibility test here makes. The
/// quotient only seeds the search; the two loops absorb its rounding.
fn fitting(weight: f64, len: usize, used: f64, budget: f64) -> usize {
    let fits = |count: usize| used + weight * count as f64 <= budget;
    let mut count = len.min(((budget - used) / weight).max(0.0) as usize);
    while count > 0 && !fits(count) {
        count -= 1;
    }
    while count < len && fits(count + 1) {
        count += 1;
    }
    count
}

/// The sectors sharing one quantum dimension `weight`. Every value of the
/// group costs the same, so for a fixed number `k` of kept values the best
/// choice is the first `k` of their merged keep order (value descending,
/// then sector, then position): the group is one concave item list, and a
/// tie inside it goes to the earlier sector exactly as in `Rank`.
struct WeightGroup {
    weight: f64,
    /// The sector of each merged entry, cut at the group's cap.
    members: Vec<usize>,
    /// The squared (rescaled) value of each merged entry.
    squares: Vec<f64>,
    /// `gains[k] = weight * Σ_{i < k} squares[i]`, non-decreasing in `k`.
    gains: Vec<f64>,
}

type MergedEntry = (f64, usize, usize);

/// One frontier state after a group: `count` values taken from that group on
/// top of state `parent` of the previous layer.
#[derive(Clone, Copy)]
struct ParetoState {
    used: f64,
    weight: f64,
    parent: usize,
    count: usize,
}

/// The fractional relaxation of the groups after a layer: their values as
/// items `(square, weight)` taken by `square` descending, the last one in
/// part. An upper bound on what those groups can add within a remaining
/// budget, since each group's own gains take its items in that order.
struct FractionalBound {
    squares: Vec<f64>,
    /// `used[i]`, `weight[i]`: the first `i` items' budget and weight.
    used: Vec<f64>,
    weight: Vec<f64>,
}

impl FractionalBound {
    fn new<'a>(items: impl Iterator<Item = &'a (f64, f64, usize)>) -> Self {
        let mut bound = Self {
            squares: Vec::new(),
            used: vec![0.0],
            weight: vec![0.0],
        };
        for &(square, weight, _) in items {
            bound.squares.push(square);
            bound.used.push(bound.used[bound.used.len() - 1] + weight);
            bound
                .weight
                .push(bound.weight[bound.weight.len() - 1] + weight * square);
        }
        bound
    }

    fn at(&self, room: f64) -> f64 {
        let whole = self.used.partition_point(|&used| used <= room) - 1;
        self.weight[whole]
            + self
                .squares
                .get(whole)
                .map_or(0.0, |&square| square * (room - self.used[whole]))
    }
}

/// The knapsack over the `D` groups as a DP whose layer `j` is a frontier of
/// `(used, weight)` states over the counts of groups `0..=j`, each extended
/// by every count of the next group that its remaining budget affords. The
/// last group needs no layer: its gains are non-decreasing, so each state
/// takes the largest count that fits.
///
/// Dominance: a layer's candidates are swept once in `used` order and a
/// candidate is dropped when the last state kept (no more budget, the most
/// weight so far) retains at least `shrink` times its weight, `shrink =
/// (1 - rtol)^(1 / (D - 1))`. With `rtol = 0` that is exact Pareto dominance,
/// and at exactly equal weight the survivor must also have lexicographically
/// larger counts in group order (groups ordered by their first sector that
/// offers a value), so the optimum returned has the lexicographically
/// largest counts among those of exactly equal computed weight.
///
/// A state is also dropped when even the fractional relaxation of the
/// remaining groups cannot lift it to the greedy solution's weight (by
/// density, skipping what does not fit), a feasible solution and so a lower
/// bound on the optimum. That test carries a relative slack of
/// `(K + 5) f64::EPSILON`, the rounding of a `K`-term sum, so rounding never
/// drops a state that can reach the optimum or tie it.
///
/// Guarantee, `s_j` the optimum's state after group `j`: by induction some
/// kept state `t_j` uses no more budget and retains at least `shrink^j`
/// times `s_j`'s weight. Extending `t_j` by the optimum's next count is
/// affordable, and adding the same non-negative gain keeps the ratio; one
/// sweep drops it only for a kept state within another factor `shrink`. The
/// last group then takes at least the optimum's count, so the result is at
/// least `shrink^(D - 1) = 1 - rtol` times the optimum. If the bound pruning
/// cuts that chain at some `t_j`, the greedy weight exceeds
/// `shrink^j` times the optimum, and the greedy solution is returned whenever
/// it beats the DP's. One sweep per layer, rather than dominance inside each
/// merge, is what keeps the loss to one factor per layer.
///
/// Size: kept states are strictly increasing in `used` and in the sweep key,
/// so for integer dimensions a layer holds at most `B + 1` states at every
/// `rtol`. For `rtol > 0` each kept weight also exceeds the previous one
/// divided by `shrink`, and at most one kept state (the first) has weight
/// zero, so a layer holds at most `2 + ln(W_max / W_min) / ln(1 / shrink)`
/// states, `W_min` the smallest positive and `W_max` the largest state
/// weight: `O(D log(W_max / W_min) / rtol)`. On the rescaled spectrum
/// `W_max < 4 B` and `W_min >= 2^-1074`, so the logarithm is at most
/// `745 + ln(4 B)` whatever the spectrum. With `rtol = 0` and non-integer
/// dimensions the bound is the number of distinct reachable budget sums,
/// exponential in `D` for a flat spectrum.
///
/// Order of the sweep: with every dimension an integer, each candidate's
/// `used` is an exact integer in `0..=B`, so the candidates are bucketed by
/// it, keeping the best per bucket, and the buckets are swept in order;
/// otherwise the `cap_j + 1` count-shifted copies of the frontier, each
/// already sorted by `used`, are merged by a heap of one cursor per count.
/// Both feed the sweep the same best candidate per `used` in the same
/// order, so they decide identically; the bound test runs only on a
/// candidate the sweep would keep, since it is monotone in weight at fixed
/// `used`.
///
/// Complexity, `F` the largest layer and `N <= (cap_j + 1) F` a layer's
/// candidates, `cap_j` the group's cap: `O(K log K)` to merge and sort the
/// items; per layer `O(K)` for its bound plus `O(N + B)` time and `O(B)`
/// working memory for integer dimensions (`O(B K)` time over all layers at
/// worst, `F <= B + 1`), or `O(N log cap_j)` time and `O(F + cap_j)`
/// working memory otherwise. The frontiers kept for reconstruction are
/// `O(D F)`.
fn max_weight_counts(
    spectra: &[WeightedSpectrum<'_>],
    orders: &[Vec<usize>],
    caps: &[usize],
    budget: f64,
    rtol: f64,
) -> Vec<usize> {
    // Exact for every value that stays normal (see `power_of_two_floor`),
    // and the largest scaled square is below 4, so no gain overflows.
    let max = full_norm_inf(spectra);
    let scale = if max == 0.0 {
        1.0
    } else {
        power_of_two_floor(max)
    };
    // Per distinct dimension, its entries `(scaled value, sector, cursor)`.
    let mut merged: Vec<(f64, Vec<MergedEntry>)> = Vec::new();
    for (sector, spectrum) in spectra.iter().enumerate() {
        if caps[sector] == 0 {
            continue;
        }
        let entries = orders[sector][..caps[sector]]
            .iter()
            .enumerate()
            .map(|(cursor, &position)| (spectrum.values[position] / scale, sector, cursor));
        match merged
            .iter_mut()
            .find(|(weight, _)| *weight == spectrum.weight)
        {
            Some((_, group)) => group.extend(entries),
            None => merged.push((spectrum.weight, entries.collect())),
        }
    }
    let groups: Vec<WeightGroup> = merged
        .into_iter()
        .map(|(weight, mut entries)| {
            entries.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            entries.truncate(fitting(weight, entries.len(), 0.0, budget));
            let squares: Vec<f64> = entries.iter().map(|&(value, ..)| value * value).collect();
            let mut sum = 0.0;
            let gains = std::iter::once(0.0)
                .chain(squares.iter().map(|&square| {
                    sum += square;
                    weight * sum
                }))
                .collect();
            WeightGroup {
                weight,
                members: entries.iter().map(|&(_, sector, _)| sector).collect(),
                squares,
                gains,
            }
        })
        .collect();
    let mut counts = vec![0; spectra.len()];
    let Some((last_group, layered)) = groups.split_last() else {
        return counts;
    };
    let shrink = if layered.is_empty() {
        1.0
    } else {
        (1.0 - rtol).powf((layered.len() as f64).recip())
    };

    let mut items: Vec<(f64, f64, usize)> = groups
        .iter()
        .enumerate()
        .flat_map(|(index, group)| {
            group
                .squares
                .iter()
                .map(move |&square| (square, group.weight, index))
        })
        .collect();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let slack = 1.0 + (items.len() + 5) as f64 * f64::EPSILON;
    // The greedy counts per group are prefixes (a skipped value's group
    // never fits again: its later values cost the same), and their weight
    // and budget are evaluated as the DP evaluates a state.
    let mut greedy = vec![0_usize; groups.len()];
    let mut room = budget;
    for &(_, weight, group) in &items {
        if weight <= room {
            room -= weight;
            greedy[group] += 1;
        }
    }
    let (greedy_used, lower) = groups.iter().zip(&greedy).fold(
        (0.0, 0.0),
        |(used, weight): (f64, f64), (group, &count)| {
            (
                used + group.weight * count as f64,
                weight + group.gains[count],
            )
        },
    );
    let lower = if greedy_used <= budget { lower } else { 0.0 };

    let root = ParetoState {
        used: 0.0,
        weight: 0.0,
        parent: 0,
        count: 0,
    };
    let mut layers: Vec<Vec<ParetoState>> = Vec::with_capacity(layered.len());
    let mut ranks = vec![0_usize];
    // Every used budget of an integer-dimension DP is an exact integer in
    // `0..=B`, so a layer's candidates can be bucketed by it instead of
    // merged; both orders feed the same sweep the same best candidate per
    // `used`, so the decision is identical.
    let mut buckets: Vec<Option<ParetoState>> =
        if !layered.is_empty() && groups.iter().all(|group| group.weight.fract() == 0.0) {
            vec![None; budget as usize + 1]
        } else {
            Vec::new()
        };
    let mut pending = BinaryHeap::new();
    for (index, group) in layered.iter().enumerate() {
        let frontier = layers
            .last()
            .map_or(std::slice::from_ref(&root), Vec::as_slice);
        let bound = FractionalBound::new(items.iter().filter(|item| item.2 > index));
        // Weight first, then the lexicographic order of the counts: the
        // parent's counts, then this group's.
        let key = |state: &ParetoState| (state.weight, ranks[state.parent], state.count);
        let mut next: Vec<ParetoState> = Vec::new();
        // The sweep, fed in `used` order and the larger key first at equal
        // `used`. Only the best candidate per `used` can be kept, and the
        // bound test is monotone in weight at fixed `used`, so it runs only
        // on a candidate the sweep would keep.
        let mut sweep = |candidate: ParetoState| {
            let viable = |candidate: &ParetoState| {
                (candidate.weight + bound.at(budget - candidate.used)) * slack >= lower
            };
            // Within one count's list two states can round to the same
            // `used` after the shift and arrive worse first. The better one
            // then replaces its dominated twin: whatever the twin dominated,
            // the replacement dominates too, so the frontier is the one the
            // best-per-`used` bucket order produces.
            if let Some(kept) = next.last_mut() {
                if kept.used == candidate.used {
                    if compare_key(&key(&candidate), &key(kept)) == Ordering::Greater
                        && viable(&candidate)
                    {
                        *kept = candidate;
                    }
                    return;
                }
            }
            let keep = next.last().is_none_or(|kept| {
                if shrink == 1.0 {
                    compare_key(&key(&candidate), &key(kept)) == Ordering::Greater
                } else {
                    candidate.weight * shrink > kept.weight
                }
            });
            if keep && viable(&candidate) {
                next.push(candidate);
            }
        };
        let extend = |parent: usize, count: usize| {
            let state = frontier[parent];
            ParetoState {
                used: state.used + group.weight * count as f64,
                weight: state.weight + group.gains[count],
                parent,
                count,
            }
        };
        if buckets.is_empty() {
            // One sorted list per count (the frontier is sorted by `used`,
            // so the states that afford `count` more values are a prefix of
            // it), merged by a heap of one cursor each.
            pending.clear();
            for count in 0..group.gains.len() {
                let cost = group.weight * count as f64;
                let afford = frontier.partition_point(|state| state.used + cost <= budget);
                if afford == 0 {
                    break;
                }
                let state = extend(0, count);
                pending.push(MergeCursor {
                    rank: ranks[0],
                    state,
                    afford,
                });
            }
            while let Some(MergeCursor { state, afford, .. }) = pending.pop() {
                sweep(state);
                if state.parent + 1 < afford {
                    let state = extend(state.parent + 1, state.count);
                    pending.push(MergeCursor {
                        rank: ranks[state.parent],
                        state,
                        afford,
                    });
                }
            }
        } else {
            for parent in 0..frontier.len() {
                for count in 0..group.gains.len() {
                    let candidate = extend(parent, count);
                    if candidate.used > budget {
                        break;
                    }
                    let slot = &mut buckets[candidate.used as usize];
                    if slot.is_none_or(|best| {
                        compare_key(&key(&candidate), &key(&best)) == Ordering::Greater
                    }) {
                        *slot = Some(candidate);
                    }
                }
            }
            for slot in &mut buckets {
                if let Some(candidate) = slot.take() {
                    sweep(candidate);
                }
            }
        }
        let mut order: Vec<usize> = (0..next.len()).collect();
        order.sort_unstable_by_key(|&index| (ranks[next[index].parent], next[index].count));
        ranks = vec![0; next.len()];
        for (rank, &index) in order.iter().enumerate() {
            ranks[index] = rank;
        }
        layers.push(next);
    }

    // The last group: the largest count that fits each state, then the most
    // weight, at an exact tie the lexicographically largest counts.
    let frontier = layers
        .last()
        .map_or(std::slice::from_ref(&root), Vec::as_slice);
    let mut best: Option<(f64, usize, usize, usize)> = None;
    for (parent, state) in frontier.iter().enumerate() {
        let count = fitting(
            last_group.weight,
            last_group.gains.len() - 1,
            state.used,
            budget,
        );
        let candidate = (
            state.weight + last_group.gains[count],
            ranks[parent],
            count,
            parent,
        );
        let better = best.is_none_or(|(weight, rank, count, _)| {
            candidate.0 > weight
                || (candidate.0 == weight && (candidate.1, candidate.2) > (rank, count))
        });
        if better {
            best = Some(candidate);
        }
    }
    let chosen = best.filter(|&(weight, ..)| shrink == 1.0 || weight >= lower);
    let Some((_, _, count, mut index)) = chosen else {
        for (group, &count) in groups.iter().zip(&greedy) {
            for &sector in &group.members[..count] {
                counts[sector] += 1;
            }
        }
        return counts;
    };
    for &sector in &last_group.members[..count] {
        counts[sector] += 1;
    }
    for (group, layer) in layered.iter().zip(&layers).rev() {
        let state = layer[index];
        for &sector in &group.members[..state.count] {
            counts[sector] += 1;
        }
        index = state.parent;
    }
    counts
}

/// A layer's candidate for the heap merge: `state` extends frontier state
/// `state.parent` by `state.count`, whose list runs to `afford`. The heap
/// pops the smallest `used` first and, at equal `used`, the larger
/// `(weight, rank, count)`; `partial_cmp` keeps `-0.0 == 0.0`, and NaN
/// never reaches here.
struct MergeCursor {
    rank: usize,
    state: ParetoState,
    afford: usize,
}

impl MergeCursor {
    fn key(&self) -> (f64, usize, usize) {
        (self.state.weight, self.rank, self.state.count)
    }
}

impl PartialEq for MergeCursor {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MergeCursor {}

impl PartialOrd for MergeCursor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeCursor {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .state
            .used
            .partial_cmp(&self.state.used)
            .unwrap_or(Ordering::Equal)
            .then_with(|| compare_key(&self.key(), &other.key()))
    }
}

/// `(weight, parent rank, count)` compared weight first, then
/// lexicographically.
fn compare_key(a: &(f64, usize, usize), b: &(f64, usize, usize)) -> Ordering {
    a.0.partial_cmp(&b.0)
        .unwrap_or(Ordering::Equal)
        .then((a.1, a.2).cmp(&(b.1, b.2)))
}

fn uniform_masks(spectra: &[WeightedSpectrum<'_>], keep: bool) -> Vec<Vec<bool>> {
    spectra
        .iter()
        .map(|spectrum| vec![keep; spectrum.values.len()])
        .collect()
}

fn threshold_masks(spectra: &[WeightedSpectrum<'_>], threshold: f64) -> Vec<Vec<bool>> {
    spectra
        .iter()
        .map(|spectrum| {
            spectrum
                .values
                .iter()
                .map(|&value| value >= threshold)
                .collect()
        })
        .collect()
}

/// TensorKit's keep order (`by = abs, rev = true`).
const KEEP: bool = true;
/// TensorKit's discard order (`by = abs, rev = false`).
const DISCARD: bool = false;

/// The positions of one sector's `values` in TensorKit's flat stable
/// `sortperm` order restricted to that sector: by magnitude (descending for
/// [`KEEP`], ascending for [`DISCARD`]), equal magnitudes by ascending
/// position.
///
/// `O(n)` for every monotone sector, ties included, in either direction, and
/// `O(n log n)` otherwise:
/// - monotone in the requested direction (a descending SVD spectrum under
///   `KEEP`): the stable sort sees one run, `n - 1` comparisons;
/// - monotone the other way (ascending magnitudes under `KEEP`, a
///   descending spectrum under `DISCARD`): the positions reversed, with each group
///   of equal values reversed back so ties stay position-ascending. Why not
///   leave this to the sort: it reverses only *strictly* descending runs, so
///   a run with exact ties (degenerate eigenvalues, `[5, 5, 4, 4]`) would
///   cost `O(n log n)`.
///
/// `partial_cmp` / `==` rather than `total_cmp`, so `-0.0` ties `0.0` as
/// under `by = abs`; NaN never reaches here (`validate_spectra`).
fn sector_order(values: &[f64], keep: bool) -> Vec<usize> {
    let reversed = values.windows(2).all(|pair| {
        if keep {
            pair[0] <= pair[1]
        } else {
            pair[0] >= pair[1]
        }
    });
    if reversed {
        let mut order: Vec<usize> = (0..values.len()).rev().collect();
        let mut start = 0;
        while start < order.len() {
            let value = values[order[start]];
            let end = start
                + order[start..]
                    .iter()
                    .take_while(|&&position| values[position] == value)
                    .count();
            order[start..end].reverse();
            start = end;
        }
        return order;
    }
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| {
        let ascending = values[a].partial_cmp(&values[b]).unwrap_or(Ordering::Equal);
        if keep {
            ascending.reverse()
        } else {
            ascending
        }
    });
    order
}

fn ordered_positions(spectra: &[WeightedSpectrum<'_>], keep: bool) -> Vec<Vec<usize>> {
    spectra
        .iter()
        .map(|spectrum| sector_order(spectrum.values, keep))
        .collect()
}

/// The out-of-range `DiscardWeight` comparison in units of
/// `2^e = floor2(rtol) * floor2(norm) * floor2(ρ ν)`, where `floor2` is
/// [`power_of_two_floor`], `ρ = rtol / floor2(rtol)` and
/// `ν = norm / floor2(norm)`, both in `[1, 2)` and exact.
///
/// `rtol * norm = ρ ν 2^e / floor2(ρ ν)`, so the budget in these units is
/// `(ρ ν / floor2(ρ ν))^2` in `[1, 4)`, formed with the single rounding of
/// `ρ ν` that the in-range `rtol * norm` also has. The bound itself is never
/// formed, so it cannot round on the subnormal grid, and `e` is carried as an
/// integer because `2^e` can lie outside the `f64` range. Each value is
/// rescaled by `2^-e` in one direction only ([`scale_by_power_of_two`]), so
/// the result is exact whenever it is normal: the decision is the in-range
/// decision for `spectrum / 2^e`. A term that overflows exceeds the budget
/// and stops the scan; a rescaled value that is not normal is below
/// `2^-1022` of the bound, and its square below `2^-2044` of the budget.
///
/// Why one integer exponent rather than dividing by the three factors in
/// turn: whichever factor goes first, a mixed-direction chain (a large
/// `floor2(norm)` with a subnormal `floor2(rtol)`) can underflow or overflow
/// an intermediate quotient whose final value is in range.
#[derive(Clone, Copy)]
struct BudgetUnits {
    exponent: i32,
    budget: f64,
}

impl BudgetUnits {
    fn new(rtol: f64, norm: f64) -> Self {
        if rtol == 0.0 || norm == 0.0 {
            // A zero budget discards exactly the zero values: in units of
            // the smallest subnormal every positive value is at least `1`.
            return Self {
                exponent: power_of_two_exponent(power_of_two_floor(0.0)),
                budget: 0.0,
            };
        }
        let norm_scale = power_of_two_floor(norm);
        let rtol_scale = power_of_two_floor(rtol);
        let product = (rtol / rtol_scale) * (norm / norm_scale);
        let product_scale = power_of_two_floor(product);
        let bound = product / product_scale;
        Self {
            exponent: power_of_two_exponent(norm_scale)
                + power_of_two_exponent(rtol_scale)
                + power_of_two_exponent(product_scale),
            budget: bound * bound,
        }
    }

    fn scaled(self, value: f64) -> f64 {
        scale_by_power_of_two(value, -self.exponent)
    }
}

/// `e` for a positive power of two `2^e`, normal or subnormal.
fn power_of_two_exponent(power: f64) -> i32 {
    let bits = power.to_bits();
    match (bits >> 52) as i32 {
        0 => 63 - bits.leading_zeros() as i32 - 1074,
        biased => biased - 1023,
    }
}

/// `value * 2^exponent`, exact whenever the result is normal.
///
/// The factors all move the same way, so an intermediate overflows only if
/// the result does, and an intermediate becomes subnormal (the only place a
/// step rounds) only if the result is subnormal too.
fn scale_by_power_of_two(mut value: f64, mut exponent: i32) -> f64 {
    const MAX_EXPONENT: i32 = f64::MAX_EXP - 1;
    const MIN_EXPONENT: i32 = f64::MIN_EXP - 1;
    let power = |exponent: i32| f64::from_bits(((exponent + MAX_EXPONENT) as u64) << 52);
    while exponent > MAX_EXPONENT {
        value *= power(MAX_EXPONENT);
        exponent -= MAX_EXPONENT;
    }
    while exponent < MIN_EXPONENT {
        value *= power(MIN_EXPONENT);
        exponent -= MIN_EXPONENT;
    }
    value * power(exponent)
}

/// A sector's next discard candidate for `DiscardWeight`: `cursor` indexes
/// that sector's discard order. `Ord` is inverted so the max-heap pops the
/// smallest value, lowest sector first; the heap holds one candidate per
/// sector, so `cursor` never needs to break a tie. Not
/// `Reverse<DescendingCandidate>`: that would break cross-sector ties toward
/// the highest sector. `partial_cmp` rather than `total_cmp` keeps
/// `-0.0 == 0.0`; NaN never reaches here (`validate_spectra`).
#[derive(Clone, Copy, Debug)]
struct TailCandidate {
    value: f64,
    sector: usize,
    cursor: usize,
}

impl PartialEq for TailCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.sector == other.sector
    }
}

impl Eq for TailCandidate {}

impl PartialOrd for TailCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TailCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .value
            .partial_cmp(&self.value)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.sector.cmp(&self.sector))
    }
}

/// A sector's next candidate for `Rank` / `RankSmallest`: `cursor` indexes
/// that sector's keep (discard) order and `value` is the heap key, the
/// magnitude (its negation). The max-heap pops the largest key, lowest
/// sector first — TensorKit's `sortperm(parent(values); rev)` over its own
/// sector order once `select_truncation` has put the slice in that order.
#[derive(Clone, Copy, Debug)]
struct DescendingCandidate {
    value: f64,
    sector: usize,
    cursor: usize,
}

impl PartialEq for DescendingCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.sector == other.sector && self.cursor == other.cursor
    }
}

impl Eq for DescendingCandidate {}

impl PartialOrd for DescendingCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DescendingCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.value
            .partial_cmp(&other.value)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.sector.cmp(&self.sector))
            .then_with(|| other.cursor.cmp(&self.cursor))
    }
}

/// The real dtype a norm is computed in: `f32` for single-precision
/// payloads, `f64` for double, as TensorKit's `real(scalartype(t))`.
#[doc(hidden)]
pub trait NormReal:
    Copy
    + PartialOrd
    + Send
    + Sync
    + Into<f64>
    + core::ops::Add<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
{
    const ZERO: Self;
    const NAN: Self;
    /// An unscaled power sum at or above this is accurate to rounding: any
    /// term that underflowed is below `MIN_POSITIVE`, under `EPSILON`
    /// relative to the sum.
    const UNSCALED_POWER_SUM_MIN: Self;
    /// `value` rounded to this dtype.
    fn from_f64(value: f64) -> Self;
    fn sqrt(self) -> Self;
    fn powf(self, p: Self) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
}

macro_rules! norm_real {
    ($t:ty) => {
        impl NormReal for $t {
            const ZERO: Self = 0.0;
            const NAN: Self = <$t>::NAN;
            const UNSCALED_POWER_SUM_MIN: Self = <$t>::MIN_POSITIVE / <$t>::EPSILON;

            #[inline]
            fn from_f64(value: f64) -> Self {
                value as $t
            }

            #[inline]
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }

            #[inline]
            fn powf(self, p: Self) -> Self {
                <$t>::powf(self, p)
            }

            #[inline]
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }

            #[inline]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
        }
    };
}
norm_real!(f32);
norm_real!(f64);

/// A finite-`p` norm from its unscaled weighted power sum `sum`, rescaled when
/// `sum` overflowed or underflowed.
///
/// Julia's `generic_norm2` / `generic_normp` (LinearAlgebra `generic.jl:468`,
/// `:498`) divide every entry by `maxabs = normInf(x)` when the unscaled sum
/// would leave the range, return `maxabs` itself when it is zero, infinite or
/// NaN, and never rescale for `p <= 1`. This runs that scaled branch only
/// after the unscaled sum proved out of range, so an in-range norm keeps one
/// pass and no division per entry, and an out-of-range one pays two more.
/// A single-pass running scale (LAPACK `dnrm2`) would charge every call a
/// division and a comparison per entry.
///
/// `scale` returns Julia's `maxabs`, or any positive scale within a factor of
/// two below it (the truncation norms pass its power-of-two floor, so the
/// scaled pass divides exactly).
///
/// Every quantity is in `F`, the norm's real dtype, and so is the range the
/// rescue protects: an `f32` sum rescales once it leaves the `f32` range.
///
/// Callers sum over all coupled sectors with one global scale. TensorKit's
/// non-UniqueFusion `_norm` instead adds `dim(c) * norm(b, p)^p` unscaled, so
/// it returns `Inf` or `0` once one weighted block power leaves the range even
/// though the norm itself is representable; symtn returns the representable
/// value.
#[doc(hidden)]
pub fn rescaled_power_norm<F: NormReal, E>(
    sum: F,
    p: f64,
    scale: impl FnOnce() -> F,
    scaled_sum: impl FnOnce(F) -> Result<F, E>,
) -> Result<F, E> {
    let root = |sum: F| {
        if p == 2.0 {
            sum.sqrt()
        } else {
            sum.powf(F::from_f64(p.recip()))
        }
    };
    if p <= 1.0 || (sum.is_finite() && sum >= F::UNSCALED_POWER_SUM_MIN) {
        return Ok(root(sum));
    }
    let scale = scale();
    if scale == F::ZERO || !scale.is_finite() {
        return Ok(scale);
    }
    Ok(scale * root(scaled_sum(scale)?))
}

/// The largest power of two at or below a finite `value > 0`; the smallest
/// subnormal, `2^-1074`, for `value == 0`.
///
/// Dividing by it is exact for every value that stays normal, so a quantity
/// computed on `spectrum / scale` is the in-range computation on an exactly
/// rescaled spectrum. Why the smallest subnormal for zero: a zero budget must
/// discard exactly the zero values, and `v / 2^-1074 >= 1` for every `v > 0`,
/// where `v * v` itself underflows to zero below about `1.5e-162`.
fn power_of_two_floor(value: f64) -> f64 {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    let bits = value.to_bits();
    if bits & EXPONENT != 0 {
        f64::from_bits(bits & EXPONENT)
    } else if bits != 0 {
        f64::from_bits(1 << (63 - bits.leading_zeros()))
    } else {
        f64::from_bits(1)
    }
}

/// `sqrt(Σ weight · Σ value²)` over the values `(sector, position)` for
/// which `summed` holds, finite whenever the result is representable.
///
/// The in-range pass is the plain unscaled sum, in stored order within a
/// sector. Out of range, the scale is the power-of-two floor of the largest
/// value summed — a maximum over every summed value, since a sector's values
/// may come in any order — so the result is exactly
/// `scale * (in-range norm of spectrum / scale)`.
fn weighted_norm(spectra: &[WeightedSpectrum<'_>], summed: impl Fn(usize, usize) -> bool) -> f64 {
    let max = || {
        let mut max = 0.0_f64;
        for (sector, spectrum) in spectra.iter().enumerate() {
            for (position, &value) in spectrum.values.iter().enumerate() {
                if summed(sector, position) {
                    max = max.max(value);
                }
            }
        }
        max
    };
    rescaled_power_norm::<f64, std::convert::Infallible>(
        weighted_square_sum(spectra, &summed, |value| value * value),
        2.0,
        || {
            let max = max();
            if max == 0.0 {
                0.0
            } else {
                power_of_two_floor(max)
            }
        },
        |scale| {
            Ok(weighted_square_sum(spectra, &summed, |value| {
                (value / scale) * (value / scale)
            }))
        },
    )
    .unwrap_or_else(|never| match never {})
}

fn weighted_square_sum(
    spectra: &[WeightedSpectrum<'_>],
    summed: &impl Fn(usize, usize) -> bool,
    square: impl Fn(f64) -> f64,
) -> f64 {
    spectra
        .iter()
        .enumerate()
        .map(|(sector, spectrum)| {
            spectrum.weight
                * spectrum
                    .values
                    .iter()
                    .enumerate()
                    .filter(|&(position, _)| summed(sector, position))
                    .map(|(_, &value)| square(value))
                    .sum::<f64>()
        })
        // Not `sum()`: its f64 identity is `-0.0`, so a decision that
        // discards nothing would report `sqrt(-0.0) = -0.0`. The norm is a
        // magnitude a caller prints and compares, and `-0` is not one.
        // Folding from `+0.0` normalizes it without changing any other total,
        // because `0.0 + x == x` for every `x` that is not `-0.0`.
        .fold(0.0_f64, |total, sector| total + sector)
}

fn full_norm(spectra: &[WeightedSpectrum<'_>]) -> f64 {
    weighted_norm(spectra, |_, _| true)
}

fn full_norm_inf(spectra: &[WeightedSpectrum<'_>]) -> f64 {
    spectra
        .iter()
        .flat_map(|spectrum| spectrum.values.iter().copied())
        .fold(0.0, f64::max)
}

fn discarded_norm(spectra: &[WeightedSpectrum<'_>], kept: &[Vec<bool>]) -> f64 {
    weighted_norm(spectra, |sector, position| !kept[sector][position])
}

#[cfg(test)]
mod tests;
