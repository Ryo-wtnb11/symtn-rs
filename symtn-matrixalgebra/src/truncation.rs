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
//! puts first: [`Truncation::Rank`] keeps it first and
//! [`Truncation::DiscardWeight`] discards it first, as TensorKit's stable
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
/// Ordering policies ([`Truncation::Rank`], [`Truncation::DiscardWeight`],
/// [`Truncation::Space`]) follow TensorKit's flat stable `sortperm` over its
/// `SectorVector`: the keep order is `|v|` descending, then sector order, then
/// position ascending; the discard order is `|v|` ascending, then sector
/// order, then position ascending. So at an exact tie within a sector,
/// `Rank` keeps the earlier position and `DiscardWeight` discards the earlier
/// position.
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
/// much depends on the policy: [`Truncation::Rank`] at a tie swaps two
/// interchangeable states, so the kept count and the discarded weight survive;
/// [`Truncation::Tolerance`] and [`Truncation::DiscardWeight`] have a
/// boundary, and a value within noise of the threshold, or a tail whose
/// cumulative weight is within noise of the budget, is kept by one run and
/// dropped by the other — a whole state's difference in both the count and the
/// weight. MatrixAlgebraKit scales its own default with the element type
/// (`src/common/defaults.jl` `defaulttol(x) = eps(real(float(one(eltype(x)))))^(2/3)`);
/// symtn has no defaults, so the scaling is the caller's.
#[derive(Clone, Debug, PartialEq)]
pub enum Truncation {
    /// Keep everything.
    Full,
    /// Keep the largest values while the quantum-dimension-weighted total
    /// dimension stays at or below the bound.
    Rank(usize),
    /// Discard values below `max(atol, rtol * norm)`, where `norm` is the
    /// weighted 2-norm of the full spectrum.
    #[non_exhaustive]
    Tolerance { atol: f64, rtol: f64 },
    /// Discard values below `max(atol, rtol * normInf)`, where `normInf` is the
    /// unweighted maximum value. This matches TensorKit `trunctol(..., p=Inf)`.
    #[non_exhaustive]
    ToleranceInf { atol: f64, rtol: f64 },
    /// Keep the values at or below `max(atol, rtol * norm)`, `norm` the
    /// weighted 2-norm of the full spectrum: MatrixAlgebraKit
    /// `trunctol(; atol, rtol, keep_below = true)`, the complement side of
    /// [`Truncation::Tolerance`] with the threshold itself kept.
    #[non_exhaustive]
    ToleranceBelow { atol: f64, rtol: f64 },
    /// Discard the smallest values while the weighted 2-norm of everything
    /// discarded stays at or below `rtol * norm`.
    #[non_exhaustive]
    DiscardWeight { rtol: f64 },
    /// Keep the smallest values while the quantum-dimension-weighted total
    /// dimension stays at or below the bound: MatrixAlgebraKit
    /// `truncrank(rank; rev = false)`, [`Truncation::Rank`] in the discard
    /// order.
    RankSmallest(usize),
    /// Keep the requested number of largest magnitudes in every coupled
    /// sector, clamped to what the spectrum offers. TensorKit
    /// `TruncationSpace`.
    ///
    /// Deviation: the kept states stay in stored order. TensorKit returns
    /// `sortperm(d; by=abs, rev=true)[1:k]` here and so also permutes the kept
    /// columns into magnitude order; a mask names the same set without an
    /// order. TensorKit is itself not uniform here: its `truncrank`, and
    /// `truncspace & truncrank`, return a mask in stored order. For a
    /// descending (SVD) spectrum both are the leading `k` states.
    Space(TruncationSpace),
    /// Keep a value only if every component keeps it: the per-sector
    /// intersection of the kept sets.
    All(Vec<Truncation>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TruncationError {
    InvalidPolicy {
        message: &'static str,
    },
    InvalidSpectrum {
        message: &'static str,
    },
    /// A [`Truncation::Space`] profile was built against a different fusion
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

impl Truncation {
    /// Keep at most `rank` weighted dimensions.
    pub fn rank(rank: usize) -> Self {
        Self::Rank(rank)
    }

    /// Discard values below the absolute cutoff.
    pub fn absolute_cutoff(atol: f64) -> Result<Self, TruncationError> {
        validate_nonnegative_finite(
            atol,
            "tolerance absolute cutoff must be finite and non-negative",
        )?;
        Ok(Self::Tolerance { atol, rtol: 0.0 })
    }

    /// Discard values below `rtol` times the weighted 2-norm.
    pub fn relative_cutoff(rtol: f64) -> Result<Self, TruncationError> {
        validate_nonnegative_finite(
            rtol,
            "tolerance relative cutoff must be finite and non-negative",
        )?;
        Ok(Self::Tolerance { atol: 0.0, rtol })
    }

    /// Keep values at or below `max(atol, rtol * norm)`, `norm` the weighted
    /// 2-norm (MatrixAlgebraKit `trunctol(; atol, rtol, keep_below = true)`).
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
    pub fn below(atol: f64, rtol: f64) -> Result<Self, TruncationError> {
        validate_nonnegative_finite(
            atol,
            "keep-below absolute cutoff must be finite and non-negative",
        )?;
        validate_nonnegative_finite(
            rtol,
            "keep-below relative cutoff must be finite and non-negative",
        )?;
        Ok(Self::ToleranceBelow { atol, rtol })
    }

    /// Keep at most `rank` weighted dimensions of the smallest values
    /// (MatrixAlgebraKit `truncrank(rank; rev = false)`).
    pub fn rank_smallest(rank: usize) -> Self {
        Self::RankSmallest(rank)
    }

    /// Discard values below `rtol` times the largest value.
    pub fn relative_inf_cutoff(rtol: f64) -> Result<Self, TruncationError> {
        validate_nonnegative_finite(
            rtol,
            "infinity-norm relative cutoff must be finite and non-negative",
        )?;
        Ok(Self::ToleranceInf { atol: 0.0, rtol })
    }

    /// Bound the relative truncation error (weighted 2-norm of the discarded
    /// tail) by `rtol`: `error <= rtol * norm` up to a rounding slack of
    /// `(n + 5) * f64::EPSILON` relative to the budget (`n` the total number
    /// of values).
    ///
    /// A state whose discard meets the budget exactly, up to that rounding,
    /// is discarded (TensorKit `SectorVector` `TruncationByError`, which
    /// breaks on `> budget`; MatrixAlgebraKit's strict `>=` would keep it).
    /// `rtol = 0` therefore discards exactly the zero values and nothing
    /// else.
    pub fn relative_error(rtol: f64) -> Result<Self, TruncationError> {
        validate_nonnegative_finite(
            rtol,
            "discard-weight tolerance must be finite and non-negative",
        )?;
        Ok(Self::DiscardWeight { rtol })
    }

    /// Keep the per-sector ranks `profile` names (TensorKit `truncspace`).
    pub fn space(profile: TruncationSpace) -> Self {
        Self::Space(profile)
    }

    /// Intersects two policies (both must keep a value).
    pub fn and(self, other: Truncation) -> Self {
        match (self, other) {
            (Truncation::Full, other) => other,
            (this, Truncation::Full) => this,
            (Truncation::All(mut components), Truncation::All(others)) => {
                components.extend(others);
                Truncation::All(components)
            }
            (Truncation::All(mut components), other) => {
                components.push(other);
                Truncation::All(components)
            }
            (this, Truncation::All(mut components)) => {
                components.insert(0, this);
                Truncation::All(components)
            }
            (this, other) => Truncation::All(vec![this, other]),
        }
    }
}

/// One coupled sector's spectrum offered to the selection: its identity, its
/// quantum dimension and its non-negative magnitudes, in the order the
/// factorization stored them.
///
/// `sector` is only read by [`Truncation::Space`], the one policy whose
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
/// belong to. It is checked against every [`Truncation::Space`] profile in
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
/// `O(K)`.
///
/// The decision does not depend on the order of `spectra`: it is taken in
/// ascending `order_key(sector)` order and `kept` is reported in the
/// caller's order. That order breaks exact cross-sector ties: the earlier
/// sector is kept first by [`Truncation::Rank`] and discarded first by
/// [`Truncation::DiscardWeight`], as TensorKit's stable `sortperm` over its
/// `SectorVector` does. Callers pass the rule's
/// [`FusionRule::sector_order_key`](symtn_core::FusionRule::sector_order_key),
/// so a tie keeps the sector TensorKit keeps.
pub fn select_truncation(
    spectra: &[WeightedSpectrum<'_>],
    truncation: &Truncation,
    rule: &RuleIdentity,
    order_key: impl Fn(SectorId) -> SectorOrderKey,
) -> Result<TruncationDecision, TruncationError> {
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

fn decide(spectra: &[WeightedSpectrum<'_>], truncation: &Truncation) -> TruncationDecision {
    let kept = kept_masks(spectra, truncation);
    let error = discarded_norm(spectra, &kept);
    TruncationDecision { kept, error }
}

/// Rejects every [`Truncation::Space`] profile in `truncation` that was built
/// against a rule other than `rule`. Recurses through [`Truncation::All`]
/// because [`Truncation::and`] can bury a profile inside a composite.
fn validate_rule(truncation: &Truncation, rule: &RuleIdentity) -> Result<(), TruncationError> {
    match truncation {
        Truncation::Space(profile) => {
            if profile.rule == *rule {
                Ok(())
            } else {
                Err(TruncationError::RuleMismatch)
            }
        }
        Truncation::All(components) => components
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

fn validate_truncation(truncation: &Truncation) -> Result<(), TruncationError> {
    match truncation {
        // A `Space` profile carries only `usize` ranks and a rule identity;
        // the rule is checked by `validate_rule` and there is no numeric
        // domain left to reject here.
        Truncation::Full
        | Truncation::Rank(_)
        | Truncation::RankSmallest(_)
        | Truncation::Space(_) => Ok(()),
        Truncation::ToleranceBelow { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "keep-below absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "keep-below relative cutoff must be finite and non-negative",
            )
        }
        Truncation::Tolerance { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "tolerance absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "tolerance relative cutoff must be finite and non-negative",
            )
        }
        Truncation::ToleranceInf { atol, rtol } => {
            validate_nonnegative_finite(
                *atol,
                "infinity-norm absolute cutoff must be finite and non-negative",
            )?;
            validate_nonnegative_finite(
                *rtol,
                "infinity-norm relative cutoff must be finite and non-negative",
            )
        }
        Truncation::DiscardWeight { rtol } => validate_nonnegative_finite(
            *rtol,
            "discard-weight tolerance must be finite and non-negative",
        ),
        Truncation::All(components) => {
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

fn kept_masks(spectra: &[WeightedSpectrum<'_>], truncation: &Truncation) -> Vec<Vec<bool>> {
    match truncation {
        Truncation::Full => uniform_masks(spectra, true),
        // TensorKit 0.17.0 (cfaa073) `findtruncated(::SectorVector, ::TruncationByOrder)`
        // (`truncation.jl:171-203`): walk the flat keep order and mark until the
        // running `dim(c)` sum overflows. Here each sector's keep order is
        // merged by a heap whose head ties go to the lower sector, which is
        // the same flat order.
        Truncation::Rank(rank) => rank_masks(spectra, *rank, KEEP),
        // The same walk in TensorKit's `rev = false` order.
        Truncation::RankSmallest(rank) => rank_masks(spectra, *rank, DISCARD),
        // MatrixAlgebraKit `findtruncated(::AbstractVector, ::TruncationByValue)`
        // is `findall(>=(atol) ∘ abs, d)`: a filter, whatever the order.
        Truncation::Tolerance { atol, rtol } => {
            threshold_masks(spectra, atol.max(rtol * full_norm(spectra)))
        }
        Truncation::ToleranceInf { atol, rtol } => {
            threshold_masks(spectra, atol.max(rtol * full_norm_inf(spectra)))
        }
        // MatrixAlgebraKit's `keep_below` filter is `≤(atol)`.
        Truncation::ToleranceBelow { atol, rtol } => {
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
        Truncation::DiscardWeight { rtol } => {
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
                || (budget >= UNSCALED_POWER_SUM_MIN && (budget * slack).is_finite());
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
        // `Truncation::Space`).
        Truncation::Space(profile) => spectra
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
        Truncation::All(components) => {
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

/// An unscaled power sum at or above this is accurate to rounding: any term
/// that underflowed is below `f64::MIN_POSITIVE`, under `EPSILON` relative to
/// the sum.
const UNSCALED_POWER_SUM_MIN: f64 = f64::MIN_POSITIVE / f64::EPSILON;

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
/// Callers sum over all coupled sectors with one global scale. TensorKit's
/// non-UniqueFusion `_norm` instead adds `dim(c) * norm(b, p)^p` unscaled, so
/// it returns `Inf` or `0` once one weighted block power leaves the range even
/// though the norm itself is representable; symtn returns the representable
/// value.
#[doc(hidden)]
pub fn rescaled_power_norm<E>(
    sum: f64,
    p: f64,
    scale: impl FnOnce() -> f64,
    scaled_sum: impl FnOnce(f64) -> Result<f64, E>,
) -> Result<f64, E> {
    let root = |sum: f64| {
        if p == 2.0 {
            sum.sqrt()
        } else {
            sum.powf(p.recip())
        }
    };
    if p <= 1.0 || (sum.is_finite() && sum >= UNSCALED_POWER_SUM_MIN) {
        return Ok(root(sum));
    }
    let scale = scale();
    if scale == 0.0 || !scale.is_finite() {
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
    rescaled_power_norm::<std::convert::Infallible>(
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
