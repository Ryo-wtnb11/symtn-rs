use crate::typed::Dest;
use std::sync::Arc;
use symtn_dense::Engine;

use crate::typed::probe::{self, Event};

use symtn_core::{U1FusionRule, U1Irrep};

use crate::typed::{ContractSpec, GradedSpace, Runtime, TensorMap, TypedData, TypedTensorRepr};

/// A warm `contract_into` replays the route resident for its destination
/// without staging, and writes what the staged `contract` writes, bit for
/// bit.
#[test]
fn warm_contract_into_plans_no_route() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let (a, b) = partial_copy_c_fixture(engine, &runtime);
    let expected = a.contract(engine, &b, &MOVED).unwrap();
    let mut destination = expected.scale(engine, 0.0).unwrap();
    let calls = probe::record();
    a.contract_into(engine, &b, &MOVED, Dest::scaled(&mut destination, 1.0, 0.0))
        .unwrap();
    assert_eq!(
        (
            calls.get(Event::ContractRouteProbe),
            calls.get(Event::ContractRoutePlanned)
        ),
        (1, 0)
    );
    let bits = |t: &TensorMap<U1FusionRule, f64>| -> Vec<u64> {
        t.dense_data()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(bits(&destination), bits(&expected));
}

/// A cold `contract_into` into a destination whose content is the staged
/// one publishes the route it compiles under that key, so the next call
/// replays it without staging. Isolated: the first call must start from an
/// empty route cache.
#[test]
fn cold_contract_into_publishes_its_route() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_COLD_CONTRACT_INTO_PUBLISHES_ITS_ROUTE",
        "typed::checked_generic_contract::copy_c_scratch_tests::cold_contract_into_publishes_its_route",
    ) {
        return;
    }
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let (a, b) = partial_copy_c_fixture(engine, &runtime);
    let spec = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 1],
        domain: &[2],
    };
    let legs = a.contract(engine, &b, &spec).unwrap();
    let (codomain, domain) = (legs.codomain(), legs.domain());
    crate::cache::clear();
    let mut destination =
        TensorMap::<U1FusionRule, f64>::zeros(engine, &runtime, &codomain, &domain).unwrap();
    let mut into = |destination: &mut TensorMap<U1FusionRule, f64>| {
        let calls = probe::record();
        a.contract_into(engine, &b, &spec, Dest::scaled(destination, 1.0, 0.0))
            .unwrap();
        calls.get(Event::ContractRoutePlanned)
    };
    assert_eq!(into(&mut destination), 1, "premise: the cold call plans");
    assert_eq!(into(&mut destination), 0);
}

/// The copyC route (contract into a temporary, then one transform into
/// the result) equals the contraction followed by the explicit permute,
/// including the temporary's inactive block.
#[test]
fn copy_c_route_equals_contract_then_permute() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let (a, b) = partial_copy_c_fixture(engine, &runtime);
    let expected = a
        .contract(
            engine,
            &b,
            &ContractSpec {
                lhs: &[2],
                rhs: &[0],
                codomain: &[0, 1],
                domain: &[2],
            },
        )
        .unwrap()
        .permute(engine, &[0, 2], &[1])
        .unwrap();
    let copy_c = probe::record();
    let actual = a.contract(engine, &b, &MOVED).unwrap();
    // What: the copyC route ran.
    assert_eq!(copy_c.get(Event::CopyCReplay), 1);
    assert_eq!(actual.codomain(), expected.codomain());
    assert_eq!(actual.domain(), expected.domain());
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
}

/// The partial-coverage fixture of `copy_c_route_equals_contract_then_permute`:
/// `c` carries charge 0 only, so the result's coupled-charge-1 block of
/// `(p, r | q)` is reached by no GEMM.
fn partial_copy_c_fixture(
    engine: &mut dyn Engine,
    runtime: &Runtime,
) -> (TensorMap<U1FusionRule, f64>, TensorMap<U1FusionRule, f64>) {
    let provider = Arc::new(U1FusionRule);
    let open = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let bond = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 4)]).unwrap();
    (
        TensorMap::rand_with_seed(engine, runtime, [&open, &open], [&bond], 3).unwrap(),
        TensorMap::rand_with_seed(engine, runtime, [&bond], [&open], 4).unwrap(),
    )
}

const MOVED: ContractSpec<'static> = ContractSpec {
    lhs: &[2],
    rhs: &[0],
    codomain: &[0, 2],
    domain: &[1],
};

/// On the copyC route the output transform writes every element,
/// so an unreached one becomes `alpha * (+0) + beta * dst` — a `-0.0`
/// becomes `+0.0` under `beta = 1` and an infinite `alpha` gives NaN, as
/// TensorKit's `tensoradd!` — while `alpha = 0` still never reads the
/// operands.
#[test]
fn copy_c_contract_into_writes_unreached_elements_through_the_transform() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let (a, b) = partial_copy_c_fixture(engine, &runtime);
    let result = a.contract(engine, &b, &MOVED).unwrap();
    let unreached: Vec<usize> = result
        .dense_data()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, value)| **value == 0.0)
        .map(|(index, _)| index)
        .collect();
    assert!(!unreached.is_empty(), "the fixture must miss a sector");
    let run = |engine: &mut dyn Engine,
               seed: f64,
               alpha: f64,
               beta: f64,
               operands: (&TensorMap<_, _>, &TensorMap<_, _>)| {
        let mut destination = result.scale(engine, 0.0).unwrap();
        let TypedTensorRepr::Owned(body) = &mut destination.repr else {
            unreachable!("a scaled dense tensor is owned")
        };
        let Some(TypedData::Dense(data)) =
            Arc::get_mut(body).and_then(|body| Arc::get_mut(&mut body.data))
        else {
            unreachable!("a fresh scaled tensor is uniquely owned and dense")
        };
        data.fill(seed);
        let copy_c = probe::record();
        operands
            .0
            .contract_into(
                engine,
                operands.1,
                &MOVED,
                Dest::scaled(&mut destination, alpha, beta),
            )
            .unwrap();
        assert_eq!(
            copy_c.get(Event::CopyCReplay),
            1,
            "the copyC route must run"
        );
        destination
    };
    let negative_zero = run(engine, -0.0, 1.0, 1.0, (&a, &b));
    for &index in &unreached {
        let value = negative_zero.dense_data().unwrap()[index];
        assert_eq!(value.to_bits(), 0.0f64.to_bits(), "-0.0 at {index}");
    }
    let infinite = run(engine, 1.0, f64::INFINITY, 1.0, (&a, &b));
    for &index in &unreached {
        assert!(infinite.dense_data().unwrap()[index].is_nan(), "{index}");
    }
    let (nan_a, nan_b) = (
        a.scale(engine, f64::NAN).unwrap(),
        b.scale(engine, f64::NAN).unwrap(),
    );
    let silent = run(engine, 0.5, 0.0, 2.0, (&nan_a, &nan_b));
    assert!(silent
        .dense_data()
        .unwrap()
        .iter()
        .all(|&value| value == 1.0));
}

/// A
/// reordered `t · D` writes the scaled `t` through one transform `_into`
/// (TensorKit's `copyC` of a `mul!` with a `Diagonal`), so the compact
/// operand is never densified and no copyC contraction runs.
#[test]
fn reordered_compact_contract_into_scales_without_densifying() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let space =
        |n| GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), n)]).unwrap();
    let (p, q, c) = (space(2), space(3), space(4));
    let t = TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&p, &q], [&c], 5)
        .unwrap();
    let spectra = c
        .sectors()
        .unwrap()
        .into_iter()
        .map(|sector| crate::typed::SectorSpectrum {
            values: vec![1.5; c.degeneracy(&sector).unwrap()],
            sector,
        })
        .collect::<Vec<_>>();
    let d = TensorMap::diagonal(engine, &runtime, &c, spectra).unwrap();
    let mut destination = t
        .contract(engine, &d, &MOVED)
        .unwrap()
        .scale(engine, 1.0)
        .unwrap();
    let densified = probe::record();
    t.contract_into(engine, &d, &MOVED, Dest::overwrite(&mut destination))
        .unwrap();
    assert_eq!(densified.get(Event::DiagonalMaterialization), 0);
    assert_eq!(densified.get(Event::CopyCReplay), 0, "no contraction ran");
    let dense_d = d.materialize(engine).unwrap();
    let expected = t.contract(engine, &dense_d, &MOVED).unwrap();
    assert_eq!(
        destination.dense_data().unwrap(),
        expected.dense_data().unwrap()
    );
}
