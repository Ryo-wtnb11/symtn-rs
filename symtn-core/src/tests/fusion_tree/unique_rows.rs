//! [`UniqueBlockMoves`] against the per-pair moves: the in-place one, bit for
//! bit, and the Artin composition of F and R.

use super::unique_braid::AlternatingZ3SquaredRule;
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

impl MultiplicityFreeRigidSymbols for AlternatingZ3SquaredRule {
    fn dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn inv_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn sqrt_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn inv_sqrt_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn twist_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn frobenius_schur_phase_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }
}

/// Bosonic Z3 in a nontrivial vertex gauge `β`: `F = dβ` and
/// `R(a, b) = β(b, a) / β(a, b)`. Symmetric, but without the trivial
/// associator certificate. Counts the symbols it is asked for.
#[derive(Default)]
struct GaugedZ3Rule {
    bends: AtomicUsize,
    crossings: AtomicUsize,
    channels: AtomicUsize,
    /// Answer with trivial F and R.
    ungauged: bool,
    /// Braid by `exp(2πi·ab/3)` instead, which tells over from under.
    anyonic: bool,
    /// Claim the trivial associator gauge.
    certified: bool,
    /// Once set, the ordered pair without a fusion channel.
    refused: OnceLock<(usize, usize)>,
}

impl GaugedZ3Rule {
    fn gauge(&self, a: usize, b: usize) -> Complex64 {
        const ANGLE: [[f64; 3]; 3] = [[0.0; 3], [0.0, 0.3, 1.1], [0.0, -0.7, 2.0]];
        if self.ungauged {
            return Complex64::ONE;
        }
        Complex64::from_polar(1.0, ANGLE[a % 3][b % 3])
    }

    fn count(counter: &AtomicUsize) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn take(counter: &AtomicUsize) -> usize {
        counter.swap(0, Ordering::Relaxed)
    }
}

impl symtn_sectors::testing::Provider for GaugedZ3Rule {}

impl FusionRule for GaugedZ3Rule {
    fn rule_identity(&self) -> RuleIdentity {
        RuleIdentity::of_type::<Self>()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        FusionStyleKind::Unique
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        if self.anyonic {
            BraidingStyleKind::Anyonic
        } else {
            BraidingStyleKind::Bosonic
        }
    }

    fn vacuum(&self) -> SectorId {
        SectorId::new(0)
    }

    fn dual(&self, sector: SectorId) -> SectorId {
        SectorId::new((3 - sector.id()) % 3)
    }

    fn fusion_channels(&self, left: SectorId, right: SectorId) -> SectorVec {
        Self::count(&self.channels);
        if self.refused.get() == Some(&(left.id(), right.id())) {
            return smallvec![];
        }
        smallvec![SectorId::new((left.id() + right.id()) % 3)]
    }

    fn nsymbol(&self, left: SectorId, right: SectorId, coupled: SectorId) -> usize {
        usize::from((left.id() + right.id()) % 3 == coupled.id())
    }
}

impl MultiplicityFreeFusionRule for GaugedZ3Rule {}

impl MultiplicityFreeFusionSymbols for GaugedZ3Rule {
    type Scalar = Complex64;

    fn has_trivial_associator_gauge(&self) -> bool {
        self.certified
    }

    fn f_symbol_scalar(
        &self,
        left: SectorId,
        middle: SectorId,
        right: SectorId,
        _coupled: SectorId,
        _left_coupled: SectorId,
        _right_coupled: SectorId,
    ) -> Complex64 {
        let (a, b, c) = (left.id(), middle.id(), right.id());
        self.gauge(b, c) * self.gauge(a, b + c) / (self.gauge(a, b) * self.gauge(a + b, c))
    }

    fn r_symbol_scalar(&self, left: SectorId, right: SectorId, _: SectorId) -> Complex64 {
        Self::count(&self.crossings);
        if self.anyonic {
            let turns = (left.id() * right.id()) as f64 / 3.0;
            return Complex64::from_polar(1.0, core::f64::consts::TAU * turns);
        }
        self.gauge(right.id(), left.id()) / self.gauge(left.id(), right.id())
    }
}

impl MultiplicityFreeRigidSymbols for GaugedZ3Rule {
    fn dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn inv_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn sqrt_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn inv_sqrt_dim_scalar(&self, _: SectorId) -> Complex64 {
        Complex64::ONE
    }

    fn twist_scalar(&self, sector: SectorId) -> Complex64 {
        let turns = if self.anyonic { sector.id().pow(2) } else { 0 } as f64 / 3.0;
        Complex64::from_polar(1.0, core::f64::consts::TAU * turns)
    }

    fn frobenius_schur_phase_scalar(&self, sector: SectorId) -> Complex64 {
        let unit = self.vacuum();
        self.f_symbol_scalar(sector, self.dual(sector), sector, sector, unit, unit)
    }

    fn b_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> Complex64 {
        Self::count(&self.bends);
        self.f_symbol_scalar(left, right, self.dual(right), left, coupled, self.vacuum())
    }
}

/// Every pair of the space whose legs hold `sectors`, with the first legs'
/// duality `codomain` and the last ones' `domain`.
fn pairs<R: MultiplicityFreeRigidSymbols>(
    rule: &R,
    sectors: &[SectorId],
    codomain: &[bool],
    domain: &[bool],
) -> Vec<FusionTreePairKey> {
    let legs = |duals: &[bool]| {
        FusionProductSpace::new(
            duals
                .iter()
                .map(|&is_dual| SectorLeg::new(sectors.iter().map(|&s| (s, 1)), is_dual))
                .collect::<Vec<_>>(),
        )
    };
    FusionTreeHomSpace::new(legs(codomain), legs(domain))
        .fusion_tree_keys(rule)
        .to_vec()
}

fn structure(rank: usize, keys: impl IntoIterator<Item = FusionTreePairKey>) -> BlockStructure {
    packed_fixture_structure(rank, keys.into_iter().map(|key| (key, vec![1; rank]))).unwrap()
}

/// Moves every block in both orientations and compares each with the per-pair
/// moves: bit for bit in place, and by `agrees` with the composition of F and
/// R. Returns the number of comparisons.
fn compare_moves<R>(
    rule: &R,
    keys: &[FusionTreePairKey],
    prepare: impl Fn() -> PreparedTreePairOperation<'static>,
    agrees: impl Fn(R::Scalar, R::Scalar) -> bool,
) -> usize
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar> + core::fmt::Debug,
{
    let operation = prepare();
    let expected = keys
        .iter()
        .map(|key| operation.execute_unique_rigid(rule, key).unwrap())
        .collect::<Vec<_>>();
    let rank = keys[0].codomain_tree().uncoupled().len() + keys[0].domain_tree().uncoupled().len();
    let destination = structure(rank, expected.iter().map(|(key, _)| key.clone()));
    let destination =
        LocallyValidatedFusionTreeBlockStructure::try_new(rule, &destination).unwrap();
    for orientation in [
        FusionTreePairOrientation::Direct,
        FusionTreePairOrientation::Adjoint,
    ] {
        let source = structure(
            rank,
            keys.iter().map(|key| match orientation {
                FusionTreePairOrientation::Direct => key.clone(),
                FusionTreePairOrientation::Adjoint => key.adjoint(),
            }),
        );
        let source = LocallyValidatedFusionTreeBlockStructure::try_new(rule, &source).unwrap();
        let mut moves =
            UniqueBlockMoves::new(prepare(), &source, &destination, orientation).unwrap();
        for (index, (key, (moved, coefficient))) in keys.iter().zip(&expected).enumerate() {
            let (block, actual) = moves.move_block(index, &mut Default::default()).unwrap();
            assert_eq!(
                destination.fusion_tree_pair_key(block).unwrap(),
                Some(moved)
            );
            assert_eq!(format!("{actual:?}"), format!("{coefficient:?}"));
            let artin = operation.execute_multiplicity_free(rule, key).unwrap();
            let [(artin_key, artin)] = &artin[..] else {
                panic!("a Unique move has one term");
            };
            assert_eq!(artin_key, moved);
            assert!(
                agrees(actual, artin.clone()),
                "{operation:?} on {key:?}: not {artin:?}"
            );
        }
    }
    2 * keys.len()
}

fn permutations(rank: usize) -> Vec<Vec<usize>> {
    let mut all = vec![vec![]];
    for axis in 0..rank {
        all = all
            .into_iter()
            .flat_map(|partial: Vec<usize>| {
                (0..=partial.len()).map(move |position| {
                    let mut next = partial.clone();
                    next.insert(position, axis);
                    next
                })
            })
            .collect();
    }
    all
}

/// Every permutation and target split of `codomain.len() + domain.len()` legs,
/// braided both ways.
fn compare_braids<R>(
    rule: &R,
    sectors: &[usize],
    codomain: &[bool],
    domain: &[bool],
    agrees: impl Fn(R::Scalar, R::Scalar) -> bool + Copy,
) -> usize
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Add<Output = R::Scalar> + Mul<Output = R::Scalar> + core::fmt::Debug,
{
    let sectors = sectors
        .iter()
        .map(|&s| SectorId::new(s))
        .collect::<Vec<_>>();
    let keys = pairs(rule, &sectors, codomain, domain);
    if keys.is_empty() {
        return 0;
    }
    let (split, rank) = (codomain.len(), codomain.len() + domain.len());
    let mut compared = 0;
    for axes in permutations(rank) {
        let axes: &'static [usize] = axes.leak();
        for target in 0..=rank {
            for levels in [(0..rank).collect::<Vec<_>>(), (0..rank).rev().collect()] {
                let levels: &'static [usize] = levels.leak();
                let prepare = || {
                    PreparedTreePairOperation::prepare_braid(
                        rule,
                        split,
                        rank - split,
                        &axes[..target],
                        &axes[target..],
                        &levels[..split],
                        &levels[split..],
                    )
                    .unwrap()
                };
                compared += compare_moves(rule, &keys, prepare, agrees);
            }
        }
    }
    compared
}

#[test]
fn unique_block_moves_match_the_pair_moves() {
    // What: for every permutation, target split and braid direction, the moves
    // of a structure equal the in-place move of each pair bit for bit and the
    // composition of F and R, with dual legs, an adjoint source, and rules
    // with fermionic signs, an R that is not symmetric in its arguments,
    // charges that are not their own dual, a gauged associator, and
    // anyonic braidings with and without one.
    let real = |actual: f64, artin: f64| (actual - artin).abs() < 1e-12;
    let complex = |actual: Complex64, artin: Complex64| (actual - artin).norm() < 1e-12;
    let semion = table_by_uuid("37fa4d16-97c6-11f1-9c13-c70bad3f9e94");
    let anyonic = GaugedZ3Rule {
        ungauged: true,
        anyonic: true,
        certified: true,
        ..Default::default()
    };
    // A gauged associator that claims the certificate: its crossings are not
    // the composition of F and R, but its bends have phases that depend on
    // the dual flags, which no rule entitled to the certificate has.
    let gauged_product = GaugedZ3Rule {
        certified: true,
        ..Default::default()
    };
    let mut compared = 0;
    for (codomain, domain) in [
        (&[false, true][..], &[true, false][..]),
        (&[true], &[false, true]),
        (&[], &[false, true]),
        (&[true, false], &[]),
        (&[false], &[]),
        (&[], &[]),
    ] {
        compared += compare_braids(&FermionParityFusionRule, &[0, 1], codomain, domain, real);
        compared += compare_braids(
            &AlternatingZ3SquaredRule,
            &[4, 5, 7],
            codomain,
            domain,
            complex,
        );
        compared += compare_braids(
            &GaugedZ3Rule::default(),
            &[0, 1, 2],
            codomain,
            domain,
            complex,
        );
        compared += compare_braids(&gauged_product, &[0, 1, 2], codomain, domain, |_, _| true);
        compared += compare_braids(&anyonic, &[0, 1, 2], codomain, domain, complex);
        compared += compare_braids(&semion, &[0, 1], codomain, domain, complex);
    }
    assert!(compared > 10_000);
}

#[test]
fn unique_block_moves_take_crossings_alone_only_under_the_certificate() {
    // What: a symmetric rule whose associator is a nontrivial gauge of one
    // braids alike in both directions, and by another number than the product
    // of its crossings, which a false certificate would give.
    let braided = |certified: bool, levels: &'static [usize]| {
        let rule = GaugedZ3Rule {
            certified,
            ..Default::default()
        };
        let keys = pairs(
            &rule,
            &[0, 1, 2].map(SectorId::new),
            &[false; 2],
            &[false; 2],
        );
        let operation = || {
            let (codomain, domain) = levels.split_at(2);
            PreparedTreePairOperation::prepare_braid(
                &rule,
                2,
                2,
                &[3, 0],
                &[1, 2],
                codomain,
                domain,
            )
            .unwrap()
        };
        let destination = structure(
            4,
            keys.iter()
                .map(|key| operation().execute_unique_rigid(&rule, key).unwrap().0),
        );
        let source = structure(4, keys.iter().cloned());
        let [source, destination] = [&source, &destination]
            .map(|side| LocallyValidatedFusionTreeBlockStructure::try_new(&rule, side).unwrap());
        let mut moves = UniqueBlockMoves::new(
            operation(),
            &source,
            &destination,
            FusionTreePairOrientation::Direct,
        )
        .unwrap();
        (0..keys.len())
            .map(|index| moves.move_block(index, &mut Default::default()).unwrap().1)
            .collect::<Vec<_>>()
    };
    let difference = |a: &[Complex64], b: &[Complex64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max)
    };
    let artin = braided(false, &[0, 1, 2, 3]);

    assert!(difference(&artin, &braided(false, &[3, 2, 1, 0])) < 1e-12);
    assert!(difference(&artin, &braided(true, &[0, 1, 2, 3])) > 1e-3);
}

#[test]
fn unique_block_moves_ask_for_bends_per_tree_and_crossings_per_sector_pair() {
    // What: the bend symbols follow the domain trees of the two structures,
    // the crossings the ordered pairs of nonunit sectors, and nothing asks
    // for the channels of a tree.
    let rule = GaugedZ3Rule {
        ungauged: true,
        certified: true,
        ..Default::default()
    };
    let sectors = [0, 1, 2].map(SectorId::new);
    let keys = pairs(&rule, &sectors, &[false; 3], &[true; 2]);
    let operation =
        || PreparedTreePairOperation::prepare_permute(&rule, 3, 2, &[4, 1], &[0, 3, 2]).unwrap();
    let destination = structure(
        5,
        keys.iter()
            .map(|key| operation().execute_unique_rigid(&rule, key).unwrap().0),
    );
    let source = structure(5, keys.iter().cloned());
    let proofs = [&source, &destination]
        .map(|side| LocallyValidatedFusionTreeBlockStructure::try_new(&rule, side).unwrap());
    for counter in [&rule.bends, &rule.crossings, &rule.channels] {
        GaugedZ3Rule::take(counter);
    }

    let mut moves = UniqueBlockMoves::new(
        operation(),
        &proofs[0],
        &proofs[1],
        FusionTreePairOrientation::Direct,
    )
    .unwrap();
    for index in 0..source.block_count() {
        moves.move_block(index, &mut Default::default()).unwrap();
    }

    // 9 domain trees of 2 legs in the source, 27 of 3 in the destination.
    assert_eq!(GaugedZ3Rule::take(&rule.bends), 9 * 2 + 27 * 3);
    // Two nonunit sectors cross in every order.
    assert_eq!(GaugedZ3Rule::take(&rule.crossings), 4);
    assert_eq!(GaugedZ3Rule::take(&rule.channels), 4);
}

#[test]
fn unique_block_moves_fail_the_blocks_that_cross_a_refused_pair() {
    // What: a pair of sectors without a fusion channel is an error of each
    // block that crosses it in that order, every time, and of no other block.
    let rule = GaugedZ3Rule {
        ungauged: true,
        certified: true,
        ..Default::default()
    };
    let keys = pairs(&rule, &[0, 1, 2].map(SectorId::new), &[false; 2], &[false]);
    let operation =
        || PreparedTreePairOperation::prepare_permute(&rule, 2, 1, &[1, 0], &[2]).unwrap();
    let moved = keys
        .iter()
        .map(|key| operation().execute_unique_rigid(&rule, key).unwrap().0)
        .collect::<Vec<_>>();
    let [source, destination] = [&keys, &moved].map(|keys| structure(3, keys.iter().cloned()));
    let [source, destination] = [&source, &destination]
        .map(|side| LocallyValidatedFusionTreeBlockStructure::try_new(&rule, side).unwrap());
    let mut moves = UniqueBlockMoves::new(
        operation(),
        &source,
        &destination,
        FusionTreePairOrientation::Direct,
    )
    .unwrap();
    rule.refused.set((1, 2)).unwrap();

    for _ in 0..2 {
        for (index, (key, moved)) in keys.iter().zip(&moved).enumerate() {
            let result = moves.move_block(index, &mut Default::default());
            let (first, second) = (SectorId::new(1), SectorId::new(2));
            if key.codomain_tree().uncoupled() == [first, second] {
                assert_eq!(
                    result.unwrap_err(),
                    CoreError::FusionChannelCount {
                        left: first,
                        right: second,
                        count: 0,
                    }
                );
            } else {
                let (block, coefficient) = result.unwrap();
                assert_eq!(
                    destination.fusion_tree_pair_key(block).unwrap(),
                    Some(moved)
                );
                assert_eq!(coefficient, Complex64::ONE);
            }
        }
    }
}

#[test]
fn unique_block_moves_name_the_missing_destination() {
    // What: a move whose destination block is absent reports the moved pair,
    // for a direct and an adjoint source, and the next block still moves.
    let rule = FermionParityFusionRule;
    let sectors = [0, 1].map(SectorId::new);
    let keys = pairs(&rule, &sectors, &[false, true], &[false]);
    let operation =
        || PreparedTreePairOperation::prepare_permute(&rule, 2, 1, &[2], &[1, 0]).unwrap();
    let moved = keys
        .iter()
        .map(|key| operation().execute_unique_rigid(&rule, key).unwrap().0)
        .collect::<Vec<_>>();
    let destination = structure(3, moved[1..].iter().cloned());
    let destination =
        LocallyValidatedFusionTreeBlockStructure::try_new(&rule, &destination).unwrap();
    for (orientation, source) in [
        (
            FusionTreePairOrientation::Direct,
            structure(3, keys.clone()),
        ),
        (
            FusionTreePairOrientation::Adjoint,
            structure(3, keys.iter().map(FusionTreePairKey::adjoint)),
        ),
    ] {
        let source = LocallyValidatedFusionTreeBlockStructure::try_new(&rule, &source).unwrap();
        let mut moves =
            UniqueBlockMoves::new(operation(), &source, &destination, orientation).unwrap();
        let scratch = &mut Default::default();

        assert_eq!(
            moves.move_block(0, scratch).unwrap_err(),
            CoreError::MissingBlockKey {
                key: Box::new(BlockKey::FusionTree(moved[0].clone())),
            }
        );
        let (block, _) = moves.move_block(1, scratch).unwrap();
        assert_eq!(
            destination.fusion_tree_pair_key(block).unwrap(),
            Some(&moved[1])
        );
    }
}
