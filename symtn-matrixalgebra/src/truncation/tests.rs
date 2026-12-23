use super::*;

/// The rule the test spectra's sector ids belong to. `select_truncation`
/// takes one; any stable identity works for the magnitude-driven
/// policies, which never look at a sector.
struct TestRule;

fn rule() -> RuleIdentity {
    RuleIdentity::of_type::<TestRule>()
}

fn other_rule() -> RuleIdentity {
    struct OtherRule;
    RuleIdentity::of_type::<OtherRule>()
}

/// Sector ids are the entry positions, so a profile keyed by position is
/// the same thing a space-derived profile would be.
fn spectra<'a>(entries: &'a [(f64, Vec<f64>)]) -> Vec<WeightedSpectrum<'a>> {
    entries
        .iter()
        .enumerate()
        .map(|(index, (weight, values))| WeightedSpectrum {
            sector: SectorId::new(index),
            weight: *weight,
            values,
        })
        .collect()
}

fn select(
    spectra: &[WeightedSpectrum<'_>],
    truncation: &Truncation,
) -> Result<TruncationDecision, TruncationError> {
    select_truncation(spectra, truncation, &rule(), |sector| {
        SectorOrderKey::position(sector.id() as u64)
    })
}

/// The kept count per sector, asserting that every mask is a prefix:
/// what TensorKit keeps on a descending spectrum without within-sector
/// ties.
#[track_caller]
fn counts(kept: &[Vec<bool>]) -> Vec<usize> {
    kept.iter()
        .map(|mask| {
            let count = mask.iter().take_while(|&&keep| keep).count();
            assert!(
                mask[count..].iter().all(|&keep| !keep),
                "{mask:?} is not a prefix"
            );
            count
        })
        .collect()
}

/// A per-sector mask keeping exactly `positions`.
fn mask(len: usize, positions: &[usize]) -> Vec<bool> {
    (0..len)
        .map(|position| positions.contains(&position))
        .collect()
}

fn profile(pairs: [(usize, usize); 2]) -> TruncationSpace {
    TruncationSpace::new(
        rule(),
        pairs.map(|(sector, rank)| (SectorId::new(sector), rank)),
    )
}

#[test]
fn a_decision_that_discards_nothing_reports_positive_zero() {
    // Rust's f64 `Sum` identity is `-0.0`, so an empty discarded tail would
    // report `sqrt(-0.0) = -0.0`. The magnitude a caller prints and compares
    // bitwise against another path's zero must be `+0.0`.
    let entries = [(1.0, vec![2.0, 1.0]), (3.0, vec![4.0, 0.5])];
    let spectra = spectra(&entries);
    for truncation in [Truncation::full(), Truncation::rank(usize::MAX)] {
        let decision = select(&spectra, &truncation).unwrap();
        assert_eq!(counts(&decision.kept), vec![2, 2]);
        assert_eq!(
            decision.error.to_bits(),
            0.0_f64.to_bits(),
            "{truncation:?} discarded nothing and must report +0.0, got {}",
            decision.error
        );
    }
}

#[test]
fn rank_budget_compares_the_dimension_sum_without_slack() {
    // What: TensorKit 0.17.0 (cfaa073) `totaldim > howmany && break`
    // (`truncation.jl:198`):
    // a state whose weight overflows the budget by any amount is not
    // kept, and one that meets it exactly is.
    let over = 1.0 + 1e-13;
    let entries = [(over, vec![2.0]), (1.0, vec![1.0])];
    let decision = select(&spectra(&entries), &Truncation::rank(1)).unwrap();
    assert_eq!(counts(&decision.kept), vec![0, 0]);
    let entries = [(1.0, vec![2.0]), (1.0, vec![1.0])];
    let decision = select(&spectra(&entries), &Truncation::rank(1)).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 0]);
}

#[test]
fn rank_budget_is_quantum_dimension_weighted() {
    let entries = [(1.0, vec![5.0, 1.0]), (3.0, vec![4.0, 0.5])];
    let spectra = spectra(&entries);
    // Budget 4: keep 5.0 (weight 1) and 4.0 (weight 3) exactly.
    let decision = select(&spectra, &Truncation::rank(4)).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 1]);
    // Budget 5: the next candidate (1.0, weight 1) fits.
    let decision = select(&spectra, &Truncation::rank(5)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
    // Budget 6: 0.5 has weight 3 and does not fit.
    let decision = select(&spectra, &Truncation::rank(6)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
}

#[test]
fn rank_ties_keep_parent_storage_order() {
    let entries = [(1.0, vec![2.0, 1.0]), (1.0, vec![2.0, 1.0])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::rank(1)).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 0]);

    let decision = select(&spectra, &Truncation::rank(3)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
}

#[test]
fn tolerance_thresholds_against_weighted_norm() {
    let entries = [(1.0, vec![4.0, 3.0, 0.1])];
    let spectra = spectra(&entries);
    let truncation = Truncation::absolute_cutoff(1.0);
    let decision = select(&spectra, &truncation).unwrap();
    assert_eq!(counts(&decision.kept), vec![2]);
    assert!((decision.error - 0.1).abs() < 1e-12);

    // norm = 5.001..., rtol 0.5 => threshold ~2.5: keeps 4 and 3.
    let truncation = Truncation::relative_cutoff(0.5);
    let decision = select(&spectra, &truncation).unwrap();
    assert_eq!(counts(&decision.kept), vec![2]);
}

#[test]
fn tolerance_inf_thresholds_against_unweighted_max() {
    let entries = [(3.0, vec![4.0, 3.0, 0.1]), (1.0, vec![2.5])];
    let spectra = spectra(&entries);
    let truncation = Truncation::relative_inf_cutoff(0.7);
    let decision = select(&spectra, &truncation).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 0]);
}

#[test]
fn and_composition_takes_the_stricter_prefix() {
    let entries = [(1.0, vec![4.0, 3.0, 2.0, 1.0])];
    let spectra = spectra(&entries);
    let combined = Truncation::rank(3).and(Truncation::absolute_cutoff(2.5));
    let decision = select(&spectra, &combined).unwrap();
    assert_eq!(counts(&decision.kept), vec![2]);

    let combined = Truncation::rank(1).and(Truncation::absolute_cutoff(0.5));
    let decision = select(&spectra, &combined).unwrap();
    assert_eq!(counts(&decision.kept), vec![1]);
}

#[test]
fn full_keeps_everything_with_zero_error() {
    let entries = [(1.0, vec![2.0, 1.0]), (2.0, vec![1.5])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::full()).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
    assert_eq!(decision.error, 0.0);
}

#[test]
fn operation_error_preserves_truncation_reasons() {
    for (error, reason) in [
        (
            TruncationError::InvalidPolicy {
                message: "tolerance must be finite",
            },
            "tolerance",
        ),
        (
            TruncationError::InvalidSpectrum {
                message: "spectrum values must be finite and non-negative",
            },
            "spectrum values",
        ),
        (TruncationError::RuleMismatch, "different fusion rule"),
    ] {
        assert!(
            matches!(symtn_tensors::OperationError::from(error), symtn_tensors::OperationError::InvalidArgument { message } if message.contains(reason))
        );
    }
}

#[test]
fn non_finite_spectrum_returns_typed_error_for_every_policy() {
    let entries = [(1.0, vec![3.0, f64::NAN, 1.0])];
    let spectra = spectra(&entries);
    let policies = [
        Truncation::rank(1),
        Truncation::absolute_cutoff(1.0),
        Truncation::relative_inf_cutoff(0.5),
        Truncation::relative_error(0.1),
        Truncation::rank(2).and(Truncation::absolute_cutoff(0.5)),
    ];

    for policy in policies {
        assert!(matches!(
            select(&spectra, &policy),
            Err(TruncationError::InvalidSpectrum { .. })
        ));
    }
}

#[test]
fn invalid_policy_is_rejected_by_the_operation() {
    // What: the builders take any value; the decision that uses the policy
    // rejects each builder's out-of-domain argument, alone or inside `and`.
    let entries = [(1.0, vec![3.0, 2.0, 1.0])];
    let spectra = spectra(&entries);
    let cases = [
        (
            Truncation::absolute_cutoff(-1.0),
            "tolerance absolute cutoff must be finite and non-negative",
        ),
        (
            Truncation::relative_cutoff(f64::INFINITY),
            "tolerance relative cutoff must be finite and non-negative",
        ),
        (
            Truncation::below(f64::NAN, 0.0),
            "keep-below absolute cutoff must be finite and non-negative",
        ),
        (
            Truncation::below(0.0, -1.0),
            "keep-below relative cutoff must be finite and non-negative",
        ),
        (
            Truncation::rank_max_weight(1, 1.0),
            "rank-max-weight tolerance must be in [0, 1)",
        ),
        (
            Truncation::rank_max_weight(1, f64::NAN),
            "rank-max-weight tolerance must be in [0, 1)",
        ),
        (
            Truncation::relative_inf_cutoff(-1.0),
            "infinity-norm relative cutoff must be finite and non-negative",
        ),
        (
            Truncation(Policy::ToleranceInf {
                atol: f64::NAN,
                rtol: 0.0,
            }),
            "infinity-norm absolute cutoff must be finite and non-negative",
        ),
        (
            Truncation::relative_error(f64::NAN),
            "discard-weight tolerance must be finite and non-negative",
        ),
        (
            Truncation::rank(3).and(Truncation::relative_error(-0.5)),
            "discard-weight tolerance must be finite and non-negative",
        ),
    ];
    for (policy, message) in cases {
        assert_eq!(
            select(&spectra, &policy),
            Err(TruncationError::InvalidPolicy { message }),
            "{policy:?}"
        );
    }
}

#[test]
fn space_profile_keeps_exactly_the_requested_prefix_counts() {
    // What: the counts come from the profile alone. The magnitudes are
    // arranged so that no magnitude-driven policy would produce `[1, 3]` —
    // sector 0 holds the three largest values — so a decision that leaked
    // into `Rank` / `Tolerance` behaviour cannot pass.
    let entries = [(1.0, vec![9.0, 8.0, 7.0]), (3.0, vec![2.0, 1.0, 0.5])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::space(profile([(0, 1), (1, 3)]))).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 3]);
    // The reported error is still the weighted 2-norm of the discarded tail.
    let expected = (8.0f64 * 8.0 + 7.0 * 7.0).sqrt();
    assert!((decision.error - expected).abs() < 1e-12);
}

#[test]
fn space_profile_treats_absent_sectors_as_rank_zero_and_clamps_the_rest() {
    // What: TensorKit reads `dim(space, c)`, which is zero for a sector the
    // target space does not carry — so an absent key drops that sector
    // entirely. A key asking for more than the spectrum has is clamped
    // rather than rejected: the prefix simply cannot be longer.
    let entries = [(1.0, vec![5.0, 4.0]), (2.0, vec![3.0])];
    let spectra = spectra(&entries);
    let sparse = TruncationSpace::new(rule(), [(SectorId::new(0), 9)]);
    let decision = select(&spectra, &Truncation::space(sparse)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 0]);
}

#[test]
fn space_profile_composes_as_a_prefix_rule() {
    // What: `and` still takes the per-sector minimum, so a profile can be
    // intersected with a magnitude rule without leaving prefix-land.
    let entries = [(1.0, vec![4.0, 3.0, 0.1]), (1.0, vec![2.0, 1.0])];
    let spectra = spectra(&entries);
    let combined =
        Truncation::space(profile([(0, 3), (1, 1)])).and(Truncation::absolute_cutoff(1.0));
    let decision = select(&spectra, &combined).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
}

#[test]
fn a_profile_from_another_rule_is_a_typed_error_before_any_selection() {
    // What: a foreign rule's sector ids name different sectors, so reading
    // them as this rule's would silently zero the spectrum out instead of
    // failing. Checked through `and` too, since a profile can be buried
    // inside a composite.
    let entries = [(1.0, vec![5.0, 4.0]), (2.0, vec![3.0])];
    let spectra = spectra(&entries);
    let foreign = TruncationSpace::new(other_rule(), [(SectorId::new(0), 1)]);

    assert_eq!(
        select(&spectra, &Truncation::space(foreign.clone())),
        Err(TruncationError::RuleMismatch)
    );
    assert_eq!(
        select(
            &spectra,
            &Truncation::rank(2).and(Truncation::space(foreign)),
        ),
        Err(TruncationError::RuleMismatch)
    );
}

#[test]
fn a_shuffled_feed_decides_exactly_as_the_ascending_one() {
    // What: the tie among the three 1.0 tails (and the 2.0 heads) is
    // broken by ascending sector, so every permutation of the feed must
    // report the same per-sector counts and the same error bits. The
    // spectra are small integers, so every partial sum of squares is exact
    // and the error bits do not depend on the summation order.
    // Ascending oracle by hand: rank(4) keeps 3.0, 2.0, 2.0 and the first
    // 1.0 (sector 0); rank(5) adds sector 1's 1.0. Sector 2 holds the
    // largest value, so no permutation coincides with the ascending one
    // by accident of magnitude.
    let entries = [
        (1.0, vec![2.0, 1.0]),
        (1.0, vec![2.0, 1.0]),
        (1.0, vec![3.0, 1.0]),
    ];
    let ascending = spectra(&entries);
    let policies = [
        (Truncation::rank(4), vec![2, 1, 1]),
        (Truncation::rank(5), vec![2, 2, 1]),
        // norm^2 = 20, budget 0.09 * 20 = 1.8: one 1.0 tail (sector 0).
        (Truncation::relative_error(0.3), vec![1, 2, 2]),
        (Truncation::relative_inf_cutoff(0.5), vec![1, 1, 1]),
        (Truncation::full(), vec![2, 2, 2]),
    ];
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for (policy, expected) in policies {
        let reference = select(&ascending, &policy).unwrap();
        assert_eq!(counts(&reference.kept), expected, "{policy:?}");
        for permutation in permutations {
            let feed: Vec<_> = permutation.iter().map(|&i| ascending[i]).collect();
            let decision = select(&feed, &policy).unwrap();
            let back: Vec<Vec<bool>> = permutation
                .iter()
                .map(|&i| reference.kept[i].clone())
                .collect();
            assert_eq!(decision.kept, back, "{policy:?} {permutation:?}");
            assert_eq!(decision.error.to_bits(), reference.error.to_bits());
        }
    }

    let mut duplicated = ascending.clone();
    duplicated[0].sector = duplicated[2].sector;
    assert!(matches!(
        select(&duplicated, &Truncation::full()),
        Err(TruncationError::InvalidSpectrum { message }) if message.contains("one spectrum")
    ));
}

#[test]
fn stored_order_spectra_select_the_tensorkit_kept_set() {
    // What: values arrive in the factorization's stored order and the
    // kept set is TensorKit's mask over those positions. Expected masks
    // from TensorKit 0.17.0 (cfaa073) `findtruncated(::SectorVector, ...)`
    // (one Trivial-like block), by hand:
    // - eigh ascending `[-3, -1, 0.5, 2]` (magnitudes `[3, 1, 0.5, 2]`):
    //   `sortperm(rev)` = `[1, 4, 2, 3]`; `truncrank(2)` keeps {0, 3};
    //   `truncerror`: norm^2 = 14.25, rtol 0.3 -> budget 1.2825 discards
    //   0.5 (0.25) and 1 (1.25 total), then 2 overflows -> {0, 3};
    //   `trunctol(atol = 1.5)` is `findall` -> {0, 3}; `truncspace(1)`
    //   -> {0}.
    // - eig arbitrary `[1, 3, 0.5, 2, 2.5]`: `truncrank(3)` keeps
    //   3, 2.5, 2 -> {1, 3, 4} (two runs).
    let entries = [(1.0, vec![3.0, 1.0, 0.5, 2.0])];
    let eigh = spectra(&entries);
    let both = mask(4, &[0, 3]);
    for policy in [
        Truncation::rank(2),
        Truncation::relative_error(0.3),
        Truncation::absolute_cutoff(1.5),
        Truncation::rank(3).and(Truncation::absolute_cutoff(1.5)),
    ] {
        let decision = select(&eigh, &policy).unwrap();
        assert_eq!(decision.kept, std::slice::from_ref(&both), "{policy:?}");
        assert!(
            (decision.error - 1.25f64.sqrt()).abs() < 1e-15,
            "{policy:?}"
        );
    }
    let one = TruncationSpace::new(rule(), [(SectorId::new(0), 1)]);
    let decision = select(&eigh, &Truncation::space(one)).unwrap();
    assert_eq!(decision.kept, [mask(4, &[0])]);

    let entries = [(1.0, vec![1.0, 3.0, 0.5, 2.0, 2.5])];
    let decision = select(&spectra(&entries), &Truncation::rank(3)).unwrap();
    assert_eq!(decision.kept, [mask(5, &[1, 3, 4])]);
    assert!((decision.error - 1.25f64.sqrt()).abs() < 1e-15);
}

#[test]
fn rank_ties_within_a_sector_keep_the_earlier_position() {
    // TensorKit `sortperm(rev = true)` is stable: of `[1, 2, 1, 2]` the
    // order is `[2, 4, 1, 3]`, so `truncrank(3)` keeps {0, 1, 3}.
    let entries = [(1.0, vec![1.0, 2.0, 1.0, 2.0])];
    let decision = select(&spectra(&entries), &Truncation::rank(3)).unwrap();
    assert_eq!(decision.kept, [mask(4, &[0, 1, 3])]);
}

#[test]
fn signed_zeros_tie_in_both_orders() {
    // `by = abs` makes -0.0 and 0.0 equal, so position decides; NaN is
    // rejected before any order is built (`validate_spectra`).
    let values = [0.0, -0.0, 0.0, 1.0];
    assert_eq!(sector_order(&values, KEEP), [3, 0, 1, 2]);
    assert_eq!(sector_order(&values, DISCARD), [0, 1, 2, 3]);
    let values = [-0.0, 0.0];
    assert_eq!(sector_order(&values, KEEP), [0, 1]);
    assert_eq!(sector_order(&values, DISCARD), [0, 1]);
}

#[test]
fn monotone_orders_equal_the_full_key_sort_with_ties() {
    // What: the `O(n)` reversal for a sector monotone the other way gives
    // exactly the full-key order `(value, position asc)`, on tie-heavy
    // spectra in both directions, plus unordered ones (the sort path).
    let full_key = |values: &[f64], keep: bool| {
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| {
            let by_value = if keep {
                values[b].partial_cmp(&values[a])
            } else {
                values[a].partial_cmp(&values[b])
            };
            by_value.unwrap().then(a.cmp(&b))
        });
        order
    };
    let descending = [
        vec![],
        vec![1.0],
        vec![5.0, 5.0, 4.0, 4.0, 4.0, 1.0, 0.0, -0.0, 0.0],
        vec![2.0, 2.0, 2.0],
        vec![3.0, 2.0, 2.0, 1.0, 1.0],
    ];
    let mut cases = 0;
    for values in descending {
        let mut ascending = values.clone();
        ascending.reverse();
        let mut shuffled = values.clone();
        shuffled.rotate_left(values.len() / 2);
        for values in [&values, &ascending, &shuffled] {
            for keep in [KEEP, DISCARD] {
                assert_eq!(
                    sector_order(values, keep),
                    full_key(values, keep),
                    "{values:?} keep {keep}"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 5 * 3 * 2);
}

#[test]
fn an_ascending_out_of_range_spectrum_scales_by_its_maximum() {
    // What (with stored order): `1e200^2` overflows, so the norm is
    // rescaled. Scaled by the first value (`1.0`) the sum stays `Inf`, the
    // threshold is `Inf` and everything was discarded; scaled by the
    // maximum the norm is `1e200` and only the `1.0` goes.
    let entries = [(1.0, vec![1.0, 1e200])];
    let ascending = spectra(&entries);
    let norm = full_norm(&ascending);
    assert!((norm - 1e200).abs() <= 1e200 * f64::EPSILON, "{norm:e}");
    for policy in [
        Truncation::relative_cutoff(0.5),
        Truncation::relative_error(0.5),
    ] {
        let decision = select(&ascending, &policy).unwrap();
        assert_eq!(decision.kept, [mask(2, &[1])], "{policy:?}");
        assert_eq!(decision.error, 1.0, "{policy:?}");
    }
    // The discarded norm takes its scale from what it sums too: here the
    // `1e200` is discarded and the `1.0` kept.
    let error = discarded_norm(&ascending, &[mask(2, &[0])]);
    assert!((error - 1e200).abs() <= 1e200 * f64::EPSILON, "{error:e}");
}

/// `sqrt(Σ weight · Σ value²)` over the selected values, summed in units
/// of their maximum: the oracle's own norm, not `weighted_norm`.
fn oracle_norm(spectra: &[WeightedSpectrum<'_>], selected: impl Fn(usize, usize) -> bool) -> f64 {
    let picked = || {
        spectra
            .iter()
            .enumerate()
            .flat_map(move |(sector, spectrum)| {
                spectrum
                    .values
                    .iter()
                    .enumerate()
                    .map(move |(position, &value)| (sector, position, value))
            })
    };
    let max = picked()
        .filter(|&(s, p, _)| selected(s, p))
        .map(|(_, _, value)| value)
        .fold(0.0, f64::max);
    if max == 0.0 {
        return 0.0;
    }
    let sum: f64 = picked()
        .filter(|&(s, p, _)| selected(s, p))
        .map(|(s, _, value)| spectra[s].weight * (value / max) * (value / max))
        .sum();
    max * sum.sqrt()
}

/// Independent oracle for the ordering policies, TensorKit's
/// `findtruncated(::SectorVector, ...)` restated: flatten every value as
/// `(value, sector, position)`, sort with the flat order spelled out as a
/// full key (so it does not lean on sort stability), and walk it with
/// the documented stop rule; `Space` sorts each sector the same way and
/// takes its rank. Shares no code with the per-sector sorts or the heap
/// merge. Sector ids are entry positions, and so is the sector order.
fn flat_oracle(spectra: &[WeightedSpectrum<'_>], truncation: &Policy) -> Vec<Vec<bool>> {
    let flat = |sector_filter: Option<usize>| -> Vec<(f64, usize, usize)> {
        spectra
            .iter()
            .enumerate()
            .filter(|&(sector, _)| sector_filter.is_none_or(|only| only == sector))
            .flat_map(|(sector, spectrum)| {
                spectrum
                    .values
                    .iter()
                    .enumerate()
                    .map(move |(position, &value)| (value, sector, position))
            })
            .collect()
    };
    let keep_key = |a: &(f64, usize, usize), b: &(f64, usize, usize)| {
        b.0.partial_cmp(&a.0)
            .unwrap()
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    };
    match truncation {
        // MatrixAlgebraKit `truncrank(rank; rev = false)`: the flat
        // stable ascending order, then the same `dim(c)` walk.
        Policy::RankSmallest(rank) => {
            let mut kept: Vec<Vec<bool>> = spectra
                .iter()
                .map(|spectrum| vec![false; spectrum.values.len()])
                .collect();
            let mut order = flat(None);
            order.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap()
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            let mut total = 0.0;
            for (_, sector, position) in order {
                total += spectra[sector].weight;
                if total > *rank as f64 {
                    break;
                }
                kept[sector][position] = true;
            }
            kept
        }
        Policy::ToleranceBelow { atol, rtol } => {
            let threshold = atol.max(rtol * oracle_norm(spectra, |_, _| true));
            spectra
                .iter()
                .map(|spectrum| spectrum.values.iter().map(|&v| v <= threshold).collect())
                .collect()
        }
        Policy::All(components) => {
            let mut kept: Vec<Vec<bool>> = spectra
                .iter()
                .map(|spectrum| vec![true; spectrum.values.len()])
                .collect();
            for component in components {
                for (mask, other) in kept.iter_mut().zip(flat_oracle(spectra, component)) {
                    for (slot, keep) in mask.iter_mut().zip(other) {
                        *slot &= keep;
                    }
                }
            }
            kept
        }
        Policy::Rank(rank) => {
            let mut kept: Vec<Vec<bool>> = spectra
                .iter()
                .map(|spectrum| vec![false; spectrum.values.len()])
                .collect();
            let mut order = flat(None);
            order.sort_by(keep_key);
            let mut total = 0.0;
            for (_, sector, position) in order {
                total += spectra[sector].weight;
                if total > *rank as f64 {
                    break;
                }
                kept[sector][position] = true;
            }
            kept
        }
        Policy::DiscardWeight { rtol } => {
            let norm = oracle_norm(spectra, |_, _| true);
            let budget = (rtol * norm) * (rtol * norm);
            let count: usize = spectra.iter().map(|spectrum| spectrum.values.len()).sum();
            let limit = budget * (1.0 + (count + 5) as f64 * f64::EPSILON);
            let mut kept: Vec<Vec<bool>> = spectra
                .iter()
                .map(|spectrum| vec![true; spectrum.values.len()])
                .collect();
            let mut order = flat(None);
            order.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap()
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            let mut total = 0.0;
            for (value, sector, position) in order {
                total += spectra[sector].weight * value * value;
                if total > limit {
                    break;
                }
                kept[sector][position] = false;
            }
            kept
        }
        Policy::Space(profile) => spectra
            .iter()
            .enumerate()
            .map(|(sector, spectrum)| {
                let mut order = flat(Some(sector));
                order.sort_by(keep_key);
                let rank = profile.rank(spectrum.sector);
                let mut mask = vec![false; spectrum.values.len()];
                for &(_, _, position) in order.iter().take(rank) {
                    mask[position] = true;
                }
                mask
            })
            .collect(),
        other => unreachable!("no flat oracle for {other:?}"),
    }
}

/// The pinned fixture (non-dyadic tenths, so partial sums round) plus an
/// SU(2)-weighted one; `(1/90)^(1/2)` puts the budget on the two smallest
/// tails up to rounding.
fn scale_fixtures() -> Vec<Vec<(f64, Vec<f64>)>> {
    vec![
        vec![
            (1.0, vec![0.9, 0.3, 0.1]),
            (1.0, vec![0.7, 0.2, 0.1]),
            (1.0, vec![0.5, 0.3, 0.1]),
        ],
        vec![
            (1.0, vec![0.8, 0.4, 0.1]),
            (2.0, vec![0.6, 0.3]),
            (3.0, vec![0.2, 0.1]),
        ],
    ]
}

const SCALE_RTOLS: [f64; 5] = [0.05, 0.1, 0.2, 0.3, 0.105_409_255_338_945_98];

fn scaled(entries: &[(f64, Vec<f64>)], scale: impl Fn(f64) -> f64) -> Vec<(f64, Vec<f64>)> {
    entries
        .iter()
        .map(|(weight, values)| (*weight, values.iter().map(|&v| scale(v)).collect()))
        .collect()
}

#[test]
fn discard_weight_decision_is_invariant_under_uniform_rescaling() {
    // What: spectrum * s scales the budget by s^2 with it, so the kept
    // sets must not move. Powers of two scale exactly (f64 and f32
    // spectra alike), so the error must scale bit for bit; powers of ten
    // round every value and must still keep the same sets.
    assert_eq!(SCALE_RTOLS[4], (1.0f64 / 90.0).sqrt());
    let mut cases = 0;
    for entries in scale_fixtures() {
        let unit = spectra(&entries);
        for rtol in SCALE_RTOLS {
            let policy = Truncation::relative_error(rtol);
            let reference = select(&unit, &policy).unwrap();
            for exponent in [-60, -30, -10, 0, 10, 30, 60] {
                let s = 2f64.powi(exponent);
                let f64_entries = scaled(&entries, |v| v * s);
                let f32_entries = scaled(&entries, |v| f64::from(v as f32 * s as f32));
                let f32_unit_entries = scaled(&entries, |v| f64::from(v as f32));
                let f32_reference = select(&spectra(&f32_unit_entries), &policy).unwrap();
                for (scaled_entries, expected) in
                    [(&f64_entries, &reference), (&f32_entries, &f32_reference)]
                {
                    let decision = select(&spectra(scaled_entries), &policy).unwrap();
                    assert_eq!(decision.kept, expected.kept, "rtol {rtol} s 2^{exponent}");
                    assert_eq!(decision.error.to_bits(), (expected.error * s).to_bits());
                    cases += 1;
                }
            }
            for exponent in -6..=6 {
                let s = 10f64.powi(exponent);
                let decision = select(&spectra(&scaled(&entries, |v| v * s)), &policy).unwrap();
                assert_eq!(decision.kept, reference.kept, "rtol {rtol} s 1e{exponent}");
                assert!((decision.error - reference.error * s).abs() <= 1e-14 * s);
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 2 * SCALE_RTOLS.len() * (7 * 2 + 13));
}

#[test]
fn discard_weight_discards_a_state_that_meets_the_budget_exactly() {
    // What: TensorKit `SectorVector` `TruncationByError` semantics — the
    // running error may equal the budget. norm = 2, rtol 0.5 -> budget
    // exactly 1: one 1.0 goes, the second would make 2 > 1. Of the four
    // equal values the earliest goes (stable ascending `sortperm`).
    // (MatrixAlgebraKit `_truncerr_impl` breaks at `>= budget` and would
    // keep all four.)
    let entries = [(1.0, vec![1.0, 1.0, 1.0, 1.0])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::relative_error(0.5)).unwrap();
    assert_eq!(decision.kept, [mask(4, &[1, 2, 3])]);
    assert_eq!(decision.error, 1.0);
}

#[test]
fn ordering_policies_match_the_flatten_and_sort_oracle() {
    // What: on a fixed grid of spectra fed both in generation order
    // (arbitrary, as `eig` stores them) and sorted descending (as SVD
    // does), with repeated values inside and across sectors, every
    // ordering policy keeps exactly the oracle's mask.
    const WEIGHTS: [f64; 6] = [1.0, 2.0, 3.0, 0.5, 2.5, 4.0];
    const VALUES: [f64; 7] = [3.0, 2.0, 1.0, 1.0, 0.5, 0.25, 0.0];
    const RTOLS: [f64; 6] = [0.0, 0.05, 0.3, 0.7, 1.0, 1.5];
    const RANKS: [usize; 5] = [0, 1, 3, 6, 40];
    // Tiny deterministic LCG; the grid is fixed, not random.
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = |bound: usize| -> usize {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    };
    let mut cases = 0;
    for sectors in [1usize, 2, 3, 5, 8] {
        for _ in 0..40 {
            let stored: Vec<(f64, Vec<f64>)> = (0..sectors)
                .map(|_| {
                    let len = next(7);
                    let values: Vec<f64> = (0..len).map(|_| VALUES[next(7)]).collect();
                    (WEIGHTS[next(6)], values)
                })
                .collect();
            let profile = TruncationSpace::new(
                rule(),
                (0..sectors).map(|sector| (SectorId::new(sector), next(5))),
            );
            let mut descending = stored.clone();
            for (_, values) in &mut descending {
                values.sort_by(|a, b| b.partial_cmp(a).unwrap());
            }
            for entries in [&stored, &descending] {
                let weighted = spectra(entries);
                let policies = RTOLS
                    .iter()
                    .map(|&rtol| Truncation::relative_error(rtol))
                    .chain(RANKS.iter().map(|&rank| Truncation::rank(rank)))
                    .chain([Truncation::space(profile.clone())])
                    // MatrixAlgebraKit `null_truncation_strategy` parts
                    // and their intersection.
                    .chain(RTOLS.iter().map(|&rtol| Truncation::below(0.25, rtol)))
                    .chain(RANKS.iter().map(|&rank| Truncation::rank_smallest(rank)))
                    .chain(RANKS.iter().map(|&rank| {
                        Truncation::below(0.0, 0.3).and(Truncation::rank_smallest(rank))
                    }));
                for policy in policies {
                    let kept = flat_oracle(&weighted, &policy.0);
                    let decision = select(&weighted, &policy).unwrap();
                    assert_eq!(decision.kept, kept, "entries {entries:?} {policy:?}");
                    let error = oracle_norm(&weighted, |s, p| !kept[s][p]);
                    assert!((decision.error - error).abs() <= 1e-12);
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 5 * 40 * 2 * (2 * RTOLS.len() + 3 * RANKS.len() + 1));
}

#[test]
fn tail_candidate_orders_signed_zeros_equal_then_lower_sector_first() {
    // `partial_cmp` treats -0.0 == 0.0, so the tie falls to the sector;
    // the heap is a max-heap, so Greater means "pops first".
    let lower = TailCandidate {
        value: -0.0,
        sector: 0,
        cursor: 0,
    };
    let higher = TailCandidate {
        value: 0.0,
        sector: 1,
        cursor: 0,
    };
    assert_eq!(lower.cmp(&higher), Ordering::Greater);
    let lower = TailCandidate {
        value: -0.0,
        sector: 1,
        cursor: 0,
    };
    let higher = TailCandidate {
        value: 0.0,
        sector: 0,
        cursor: 0,
    };
    assert_eq!(lower.cmp(&higher), Ordering::Less);
}

#[test]
fn discard_weight_cross_sector_ties_go_to_the_lower_sector() {
    // norm^2 = 21; rtol 0.31 -> budget 2.018 admits exactly two 1.0^2.
    // Sectors 0 and 1 lose their tails; sector 2 keeps its 1.0. The
    // inverted tie rule (highest sector first) would give [2, 1, 0].
    let entries = [
        (1.0, vec![3.0, 1.0]),
        (1.0, vec![3.0, 1.0]),
        (1.0, vec![1.0]),
    ];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::relative_error(0.31)).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 1, 1]);
    assert!((decision.error - 2f64.sqrt()).abs() < 1e-12);
}

#[test]
fn discard_weight_within_sector_ties_discard_the_earlier_position() {
    // What: TensorKit's `TruncationByError` walks the
    // ascending stable `sortperm`, so of equal values the earlier
    // position goes first, even on a descending SVD spectrum.
    // TensorKit 0.17.0 (cfaa073) `findtruncated` gives these masks.
    // norm^2 = 14; rtol 0.6 -> budget 5.04 admits two of the three 2*1^2.
    let entries = [(2.0, vec![2.0, 1.0, 1.0, 1.0])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(0.6)).unwrap();
    assert_eq!(decision.kept, [mask(4, &[0, 3])]);
    assert!((decision.error - 2.0).abs() < 1e-12);
    // `[3, 1, 1]`, norm^2 = 11; rtol 0.35 -> budget 1.3475 admits one 1.
    let entries = [(1.0, vec![3.0, 1.0, 1.0])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(0.35)).unwrap();
    assert_eq!(decision.kept, [mask(3, &[0, 2])]);
    assert_eq!(decision.error, 1.0);
}

#[test]
fn discard_weight_stops_at_the_first_failure() {
    // Tails ascending: 1.0 (w=4, cost 4) then 1.5 (w=1, cost 2.25).
    // norm^2 = 131.25; rtol 0.16 -> budget 3.36. The first candidate
    // fails, so nothing is discarded even though 2.25 alone would fit.
    let entries = [(4.0, vec![5.0, 1.0]), (1.0, vec![5.0, 1.5])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::relative_error(0.16)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 2]);
    assert_eq!(decision.error, 0.0);
}

#[test]
fn discard_weight_zero_values_cost_nothing() {
    let entries = [(1.0, vec![1.0, 0.0, -0.0]), (3.0, vec![0.0])];
    let mixed = spectra(&entries);
    let decision = select(&mixed, &Truncation::relative_error(0.0)).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 0]);
    assert_eq!(decision.error, 0.0);

    let entries = [(1.0, vec![0.0, 0.0]), (2.0, vec![-0.0])];
    let all_zero = spectra(&entries);
    let decision = select(&all_zero, &Truncation::relative_error(0.0)).unwrap();
    assert_eq!(counts(&decision.kept), vec![0, 0]);
    assert_eq!(decision.error, 0.0);
}

#[test]
fn discard_weight_skips_empty_sectors() {
    // norm^2 = 8.75; rtol 0.4 -> budget 1.4 admits both 0.5 tails
    // (costs 0.5 and 0.25) but not 2.0 (cost 8).
    let entries = [
        (1.0, vec![]),
        (2.0, vec![2.0, 0.5]),
        (1.0, vec![]),
        (1.0, vec![0.5]),
    ];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::relative_error(0.4)).unwrap();
    assert_eq!(counts(&decision.kept), vec![0, 1, 0, 0]);
    assert!((decision.error - 0.75f64.sqrt()).abs() < 1e-12);

    let decision = select(&[], &Truncation::relative_error(0.5)).unwrap();
    assert!(decision.kept.is_empty());
    assert_eq!(decision.error, 0.0);
}

#[test]
fn discard_weight_no_all_and_partial_discard() {
    // norm^2 = 9 + 4 + 1 + 2 * 6.25 = 26.5.
    let entries = [(1.0, vec![3.0, 2.0, 1.0]), (2.0, vec![2.5])];
    let spectra = spectra(&entries);
    let decision = select(&spectra, &Truncation::relative_error(0.0)).unwrap();
    assert_eq!(counts(&decision.kept), vec![3, 1]);
    let decision = select(&spectra, &Truncation::relative_error(1.0)).unwrap();
    assert_eq!(counts(&decision.kept), vec![0, 0]);
    // budget 2.385: 1.0 fits, then 2.0 (cost 4) fails.
    let decision = select(&spectra, &Truncation::relative_error(0.3)).unwrap();
    assert_eq!(counts(&decision.kept), vec![2, 1]);
    assert!((decision.error - 1.0).abs() < 1e-12);
}

#[test]
fn discard_weight_composes_as_per_sector_minimum() {
    let entries = [(1.0, vec![4.0, 3.0, 2.0, 1.0]), (2.0, vec![3.5, 0.5])];
    let spectra = spectra(&entries);
    let rank = Truncation::rank(3);
    let error = Truncation::relative_error(0.3);
    let by_rank = select(&spectra, &rank).unwrap().kept;
    let by_error = select(&spectra, &error).unwrap().kept;
    assert_ne!(by_rank, by_error, "fixture must make both components bind");
    let expected: Vec<Vec<bool>> = by_rank
        .iter()
        .zip(&by_error)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a & b).collect())
        .collect();

    for combined in [
        rank.clone().and(error.clone()),
        error.clone().and(rank.clone()),
    ] {
        let decision = select(&spectra, &combined).unwrap();
        assert_eq!(decision.kept, expected);
        assert_eq!(decision.error, discarded_norm(&spectra, &decision.kept));
    }
}

#[test]
fn out_of_range_powers_of_two_scale_norms_and_decisions_exactly() {
    // What: at `2^±700` and beyond every square leaves the `f64`
    // range, yet the norm is representable. Scaling by a power of two is
    // exact, so the kept counts must equal the unit spectrum's and the
    // error must scale bit for bit, for every norm-driven policy.
    let mut cases = 0;
    for entries in scale_fixtures() {
        let unit = spectra(&entries);
        for rtol in SCALE_RTOLS {
            for policy in [
                Truncation::relative_error(rtol),
                Truncation::relative_cutoff(rtol),
                Truncation::rank(3),
            ] {
                let reference = select(&unit, &policy).unwrap();
                for exponent in [-1000, -700, -540, 540, 700, 1000] {
                    let s = 2f64.powi(exponent);
                    let decision = select(&spectra(&scaled(&entries, |v| v * s)), &policy).unwrap();
                    assert_eq!(decision.kept, reference.kept, "{policy:?} s 2^{exponent}");
                    assert_eq!(
                        decision.error.to_bits(),
                        (reference.error * s).to_bits(),
                        "{policy:?} s 2^{exponent}"
                    );
                    assert_eq!(
                        full_norm(&spectra(&scaled(&entries, |v| v * s))).to_bits(),
                        (full_norm(&unit) * s).to_bits()
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 2 * SCALE_RTOLS.len() * 3 * 6);
}

#[test]
fn a_zero_budget_discards_exactly_the_zero_values_even_when_squares_underflow() {
    // What: `relative_error(0)` keeps every positive value (its type-level
    // contract). `1e-170^2` underflows to zero, so an unscaled budget of
    // zero would discard it; the error is zero, not `1e-170`.
    let entries = [(1.0, vec![1e-170, 0.0]), (2.0, vec![3e-200])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(0.0)).unwrap();
    assert_eq!(counts(&decision.kept), [1, 1]);
    assert_eq!(decision.error.to_bits(), 0.0f64.to_bits());
}

#[test]
fn a_budget_whose_square_underflows_is_compared_in_scaled_units() {
    // What: norm 1, rtol 1e-170 -> budget `1e-340`, below the `f64`
    // range, as is every tail square. Ascending, `8e-171 <= 1e-170` is
    // discarded; with `9e-171` the tail norm is `sqrt(64 + 81) 1e-171
    // ≈ 1.2e-170`, over the bound, so it is kept. Unscaled, the budget
    // and both squares are zero and both would be discarded.
    let entries = [(1.0, vec![1.0, 9e-171, 8e-171])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(1e-170)).unwrap();
    assert_eq!(counts(&decision.kept), [2]);
    // Relative, as `error / 1e-171`: the absolute tolerance would accept
    // zero here. One value reaches the error.
    crate::test_numerics::numerics::assert_close("error", decision.error / 1e-171, 8.0, 1);
}

#[test]
fn a_budget_whose_slack_overflows_is_compared_in_scaled_units() {
    // What: `rtol * norm = 1.3407807929942596e154` puts the budget in
    // `(MAX / (1 + (n + 5) eps), MAX]`: finite, but `limit` overflows, and
    // `next > Inf` never stops the scan. Exact oracle (Python
    // `fractions.Fraction` over these f64 values): with
    // `B = rtol^2 * Σ w v^2`, the weighted `2^1000` tail is at most `B`
    // (`B / 2^1000 ≈ 1.68e7`, `≈ 8.4e6` with weight 2), and the whole
    // spectrum is not (`rtol < 1`). So one value is discarded and the error
    // is `sqrt(w) 2^500`.
    let rtol = 1.3407807929942596e154 * 2f64.powi(-530);
    for weight in [1.0, 2.0] {
        let entries = [(1.0, vec![2f64.powi(530)]), (weight, vec![2f64.powi(500)])];
        let unit = spectra(&entries);
        let bound = rtol * full_norm(&unit);
        let n = 2.0;
        assert!(bound * bound <= f64::MAX);
        assert!((bound * bound * (1.0 + (n + 5.0) * f64::EPSILON)).is_infinite());
        let decision = select(&unit, &Truncation::relative_error(rtol)).unwrap();
        assert_eq!(counts(&decision.kept), [1, 0], "weight {weight}");
        // Exact: one dyadic term, `sqrt(w)` rounded once.
        assert_eq!(decision.error, weight.sqrt() * 2f64.powi(500));
    }
    // The same window with both values in one sector.
    let entries = [(1.0, vec![2f64.powi(530), 2f64.powi(500)])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(rtol)).unwrap();
    assert_eq!(counts(&decision.kept), [1]);
    assert_eq!(decision.error, 2f64.powi(500));
}

#[test]
fn a_subnormal_bound_is_not_rounded_before_the_comparison() {
    // What: `rtol * norm` with `rtol = 3 * 2^-1074`, norm `≈ 1.9` is
    // `≈ 5.7 * 2^-1074`, which rounds to `6 * 2^-1074` on the subnormal
    // grid. Exact oracle (Python `fractions.Fraction`): the tail
    // `6 * 2^-1074` squared over `rtol^2 * norm^2` is `1 / 0.9025 > 1`,
    // so it must be kept and the error is zero.
    let tiny = f64::from_bits(1);
    let entries = [(1.0, vec![1.9, 6.0 * tiny])];
    let decision = select(&spectra(&entries), &Truncation::relative_error(3.0 * tiny)).unwrap();
    assert_eq!(counts(&decision.kept), [2]);
    assert_eq!(decision.error.to_bits(), 0.0f64.to_bits());
}

#[test]
fn a_large_norm_with_a_subnormal_rtol_keeps_the_rescaling_exact() {
    // What: `floor2(norm) = 1024` and `floor2(rtol)` subnormal. Dividing
    // by the norm's scale first put the tail on the subnormal grid and
    // discarded it. Exact oracle (Python `fractions.Fraction` over these
    // f64 values): `v / (rtol * norm)` is `1.4900853664633535` for A and
    // `1.0189416273584906` for B, both above 1, so both keep everything
    // and report a zero error.
    let tiny = f64::from_bits(1);
    for (first, tail, rtol) in [
        (1.0001 * 1024.0, 1526.0 * tiny, tiny),
        ((5.3 / 3.0) * 1024.0, 5530.0 * tiny, 3.0 * tiny),
    ] {
        let entries = [(1.0, vec![first, tail])];
        let decision = select(&spectra(&entries), &Truncation::relative_error(rtol)).unwrap();
        assert_eq!(counts(&decision.kept), [2], "tail {tail:e} rtol {rtol:e}");
        assert_eq!(decision.error.to_bits(), 0.0f64.to_bits());
    }
}

#[test]
fn power_of_two_rescaling_is_exact_across_the_whole_exponent_range() {
    let tiny = f64::from_bits(1);
    for (power, exponent) in [
        (tiny, -1074),
        (f64::MIN_POSITIVE, -1022),
        (1.0, 0),
        (2f64.powi(1023), 1023),
    ] {
        assert_eq!(power_of_two_exponent(power), exponent);
    }
    assert_eq!(
        scale_by_power_of_two(1.5, -2148).to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(scale_by_power_of_two(tiny, 2097), 2f64.powi(1023));
    assert_eq!(scale_by_power_of_two(2f64.powi(1023), -2097), tiny);
    assert_eq!(
        scale_by_power_of_two(3.0 * tiny, 2000),
        3.0 * 2f64.powi(926)
    );
    assert!(scale_by_power_of_two(1.0, 2048).is_infinite());
}

/// The golden ratio, Fibonacci's `d_τ`.
const PHI: f64 = std::f64::consts::GOLDEN_RATIO;

/// Deterministic LCG for the seeded spectra below.
fn lcg(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed;
    move |bound| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    }
}

/// `Σ_c d_c Σ_{kept} σ²`.
fn retained(spectra: &[WeightedSpectrum<'_>], kept: &[Vec<bool>]) -> f64 {
    spectra
        .iter()
        .zip(kept)
        .map(|(spectrum, mask)| {
            spectrum.weight
                * spectrum
                    .values
                    .iter()
                    .zip(mask)
                    .filter(|&(_, &keep)| keep)
                    .map(|(&value, _)| value * value)
                    .sum::<f64>()
        })
        .sum()
}

/// Brute force over every count vector: the optimal weight and, among the
/// optima, the lexicographically largest counts per distinct dimension
/// (dimensions ordered by their first non-empty sector), then per sector,
/// with their masks (the `r_c` largest values, earlier position first at a
/// tie).
fn brute_force_max_weight(spectra: &[WeightedSpectrum<'_>], rank: usize) -> (f64, Vec<Vec<bool>>) {
    let sorted: Vec<Vec<usize>> = spectra
        .iter()
        .map(|spectrum| {
            let mut order: Vec<usize> = (0..spectrum.values.len()).collect();
            order.sort_by(|&a, &b| {
                spectrum.values[b]
                    .partial_cmp(&spectrum.values[a])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            order
        })
        .collect();
    let mut dims: Vec<f64> = Vec::new();
    for spectrum in spectra.iter().filter(|s| !s.values.is_empty()) {
        if !dims.contains(&spectrum.weight) {
            dims.push(spectrum.weight);
        }
    }
    let mut counts = vec![0usize; spectra.len()];
    let mut best: Option<(f64, Vec<usize>, Vec<usize>)> = None;
    loop {
        let dimension: f64 = spectra
            .iter()
            .zip(&counts)
            .map(|(spectrum, &count)| spectrum.weight * count as f64)
            .sum();
        if dimension <= rank as f64 {
            let weight: f64 = spectra
                .iter()
                .zip(&sorted)
                .zip(&counts)
                .map(|((spectrum, order), &count)| {
                    spectrum.weight
                        * order[..count]
                            .iter()
                            .map(|&p| spectrum.values[p] * spectrum.values[p])
                            .sum::<f64>()
                })
                .sum();
            let per_dim: Vec<usize> = dims
                .iter()
                .map(|&d| {
                    spectra
                        .iter()
                        .zip(&counts)
                        .filter(|(s, _)| s.weight == d)
                        .map(|(_, &c)| c)
                        .sum()
                })
                .collect();
            let better = match &best {
                None => true,
                Some((top, top_dims, top_counts)) => {
                    weight > *top
                        || (weight == *top && (&per_dim, &counts) > (top_dims, top_counts))
                }
            };
            if better {
                best = Some((weight, per_dim, counts.clone()));
            }
        }
        let Some(sector) = (0..spectra.len()).find(|&s| counts[s] < spectra[s].values.len()) else {
            break;
        };
        counts[sector] += 1;
        counts[..sector].iter_mut().for_each(|count| *count = 0);
    }
    let (weight, _, counts) = best.unwrap();
    let masks = spectra
        .iter()
        .zip(&sorted)
        .zip(&counts)
        .map(|((spectrum, order), &count)| {
            let mut mask = vec![false; spectrum.values.len()];
            order[..count].iter().for_each(|&p| mask[p] = true);
            mask
        })
        .collect();
    (weight, masks)
}

/// `Σ_c d_c r_c` of a decision.
fn kept_dimension(spectra: &[WeightedSpectrum<'_>], kept: &[Vec<bool>]) -> f64 {
    spectra
        .iter()
        .zip(kept)
        .map(|(s, m)| s.weight * m.iter().filter(|&&k| k).count() as f64)
        .sum()
}

#[test]
fn rank_max_weight_matches_brute_force() {
    // What: against the brute-force knapsack optimum, for integer (SU(2)),
    // irrational (Fibonacci) and Fibonacci ⊠ SU(2) (1, φ, 2, 2φ) quantum
    // dimensions over spectra in arbitrary stored order, random, flat and
    // near-flat (the subset-sum regime): with `rtol = 0` the retained weight
    // is the optimum, and with `rtol > 0` it is at least `1 - rtol` of it,
    // within the budget. Integer dimensions with dyadic or flat values make
    // every sum exact, so exact ties are frequent there and the exact kept
    // set must follow the tie rule exactly: lexicographically largest counts
    // per dimension, then per sector.
    const DYADIC: [f64; 6] = [1.0, 0.75, 0.5, 0.5, 0.25, 0.0];
    let mut next = lcg(0x9E37_79B9_7F4A_7C15);
    for (dims, integer) in [
        (&[1.0, 2.0, 3.0, 5.0][..], true),
        (&[1.0, PHI][..], false),
        (&[1.0, PHI, 2.0, 2.0 * PHI][..], false),
    ] {
        for flatness in 0..3 {
            for _ in 0..200 {
                let mut index = 0.0;
                let entries: Vec<(f64, Vec<f64>)> = (0..1 + next(4))
                    .map(|_| {
                        let values = (0..next(5))
                            .map(|_| match flatness {
                                0 if integer => DYADIC[next(DYADIC.len())],
                                0 => next(1000) as f64 / 1000.0,
                                1 => 1.0,
                                _ => {
                                    index += 1.0;
                                    1.0 - 1e-6 * index
                                }
                            })
                            .collect();
                        (dims[next(dims.len())], values)
                    })
                    .collect();
                let weighted = spectra(&entries);
                for rank in 0..=14 {
                    let (optimum, masks) = brute_force_max_weight(&weighted, rank);
                    for rtol in [0.0, 1e-3, 1e-1] {
                        let policy = Truncation::rank_max_weight(rank, rtol);
                        let decision = select(&weighted, &policy).unwrap();
                        if rtol == 0.0 && integer && flatness < 2 {
                            assert_eq!(decision.kept, masks, "{entries:?} rank {rank}");
                            continue;
                        }
                        assert!(kept_dimension(&weighted, &decision.kept) <= rank as f64);
                        let weight = retained(&weighted, &decision.kept);
                        let rounding = 1e-12 * optimum.max(1.0);
                        assert!(
                            weight >= (1.0 - rtol) * optimum - rounding
                                && weight <= optimum + rounding,
                            "{entries:?} rank {rank} rtol {rtol}: {weight} vs {optimum}"
                        );
                    }
                }
            }
        }
    }
    // A spectrum where the bound pruning cuts the approximation's chain,
    // so only the greedy fallback keeps the guarantee.
    let entries = [
        (1.0, vec![0.5]),
        (PHI, vec![0.7, 0.5, 0.3, 0.3]),
        (PHI, vec![0.5, 0.7]),
        (PHI, vec![]),
        (1.0, vec![1.0, 1.0, 0.1]),
        (3.0 * PHI, vec![0.9, 0.5, 0.1]),
    ];
    let weighted = spectra(&entries);
    let (optimum, _) = brute_force_max_weight(&weighted, 8);
    let policy = Truncation::rank_max_weight(8, 0.3);
    let decision = select(&weighted, &policy).unwrap();
    assert!(retained(&weighted, &decision.kept) >= 0.7 * optimum);
    // An exact tie between two irrational-dimension sectors keeps the
    // earlier sector.
    let entries = [(PHI, vec![1.0]), (PHI, vec![1.0])];
    let policy = Truncation::rank_max_weight(2, 0.0);
    let decision = select(&spectra(&entries), &policy).unwrap();
    assert_eq!(counts(&decision.kept), vec![1, 0]);
}

#[test]
fn rank_max_weight_with_one_dim_is_rank() {
    // What: when every sector has the same quantum dimension the knapsack
    // is "keep the largest that fit", so the kept set is `Rank`'s, exact
    // ties across sectors and zeros included, at every `rtol` (one
    // dimension needs no approximation). Non-dyadic values make the tied
    // sums round, so rounding must not decide the tie.
    const VALUES: [f64; 7] = [0.9, 0.7, 0.3, 1.0, 0.5, 0.1, 0.0];
    let entries = [
        (1.0, vec![0.1, 0.9, 0.7]),
        (1.0, vec![0.3, 0.3, 0.9]),
        (1.0, vec![]),
        (1.0, vec![0.7, 0.9, 0.7, 0.3]),
    ];
    let weighted = spectra(&entries);
    assert_eq!(
        select(&weighted, &Truncation::rank_max_weight(4, 0.0))
            .unwrap()
            .kept,
        select(&weighted, &Truncation::rank(4)).unwrap().kept
    );
    let mut next = lcg(0xD1B5_4A32_D192_ED03);
    for d in [1.0, 3.0, PHI] {
        for _ in 0..300 {
            let entries: Vec<(f64, Vec<f64>)> = (0..1 + next(5))
                .map(|_| {
                    let len = next(6);
                    (d, (0..len).map(|_| VALUES[next(VALUES.len())]).collect())
                })
                .collect();
            let weighted = spectra(&entries);
            for rank in 0..=25 {
                for rtol in [0.0, 1e-3, 0.5] {
                    let policy = Truncation::rank_max_weight(rank, rtol);
                    assert_eq!(
                        select(&weighted, &policy).unwrap().kept,
                        select(&weighted, &Truncation::rank(rank)).unwrap().kept,
                        "{entries:?} rank {rank} rtol {rtol}"
                    );
                }
            }
        }
    }
}

#[test]
fn rank_max_weight_keeps_the_heavy_multiplet() {
    // What: budget 5 over spin 0 (σ = 1.0), spin 2 (σ = 0.9) and spin 1/2
    // (σ = 0.5): the optimum is the spin-2 value alone (4.05), where `Rank`
    // keeps 1.0 and stops (1.0).
    let entries = [(1.0, vec![1.0]), (5.0, vec![0.9]), (2.0, vec![0.5])];
    let decision = select(&spectra(&entries), &Truncation::rank_max_weight(5, 0.0)).unwrap();
    assert_eq!(counts(&decision.kept), vec![0, 1, 0]);
}

#[test]
fn rank_max_weight_edges() {
    // What: a zero budget keeps nothing, an empty spectrum is a valid empty
    // decision, and a budget at least the full dimension keeps everything.
    for d in [3.0, PHI] {
        let entries = [(1.0, vec![2.0, 1.0]), (d, vec![]), (d, vec![1.5, 0.5])];
        let weighted = spectra(&entries);
        let none = select(&weighted, &Truncation::rank_max_weight(0, 0.0)).unwrap();
        assert_eq!(counts(&none.kept), vec![0, 0, 0]);
        let full = (2.0 + 2.0 * d).ceil() as usize;
        let all = select(&weighted, &Truncation::rank_max_weight(full, 0.0)).unwrap();
        assert_eq!(counts(&all.kept), vec![2, 0, 2]);
    }
    let empty = select(&[], &Truncation::rank_max_weight(3, 0.0)).unwrap();
    assert!(empty.kept.is_empty());
}
