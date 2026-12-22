//! `network!`: every written form builds the `Network` `contract!` builds
//! from the same notation, returns its operands in written order, and
//! `Network::plan` + `PlannedNetwork::execute` on them gives `contract!`'s
//! result.
//!
//! "Same `Network`" is observed through the Runtime's plan cache, whose key
//! hashes every `Network` field: after `contract!` plans once (a miss),
//! `Network::contract` of the `network!` pair is a hit and adds no entry.

use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{Complex64, Engine, GradedSpace, Runtime, TensorMap};
use symtn_network::{
    contract, network, plan_cache_stats, GreedyDenseOptimizer, NetworkExecutionWorkspace,
};

use crate::legs::su2_leg_2_2_1;

fn counts(runtime: &Runtime) -> (u64, u64) {
    let stats = plan_cache_stats(runtime);
    (stats.hits, stats.misses)
}

struct Svd<T> {
    u: T,
}

/// One notation form: `contract!` plans the network (a miss); the `network!`
/// pair hits that plan (the same Network), borrows the written operands in
/// order, and planning it explicitly gives `contract!`'s result.
macro_rules! same {
    ($engine:ident, $runtime:ident; $expected:expr, $pair:expr, [$($operand:expr),*]) => {{
        let expected = $expected;
        let (network, operands) = $pair;
        let written: Vec<*const _> = vec![$(::std::ptr::from_ref($operand)),*];
        let borrowed: Vec<*const _> =
            operands.iter().map(|operand| ::std::ptr::from_ref(*operand)).collect();
        assert_eq!(borrowed, written);
        let before = counts(&$runtime);
        let cached = network.contract($engine, &operands).unwrap();
        assert_eq!(counts(&$runtime), (before.0 + 1, before.1));
        let planned = network.plan(&operands, &GreedyDenseOptimizer).unwrap();
        let mut workspace = NetworkExecutionWorkspace::default();
        let executed = planned.execute($engine, &operands, &mut workspace).unwrap();
        for result in [&cached, &executed] {
            assert_eq!(
                (result.codomain(), result.domain()),
                (expected.codomain(), expected.domain())
            );
            crate::numerics::assert_entries_close(
                stringify!($pair),
                result.dense_data().unwrap(),
                expected.dense_data().unwrap(),
            );
        }
        executed
    }};
}

macro_rules! forms {
    ($name:ident, $d:ty, $space:expr) => {
        #[test]
        fn $name() {
            let engine = &mut symtn::typed::CpuEngine::serial();
            let runtime = Runtime::new();
            let v = $space;
            let rand = |engine: &mut dyn Engine, codomain: &[&_], domain: &[&_], seed| {
                TensorMap::<_, $d>::rand_with_seed(
                    engine,
                    &runtime,
                    codomain.iter().copied(),
                    domain.iter().copied(),
                    seed,
                )
                .unwrap()
            };
            let a = rand(engine, &[&v], &[&v], 1);
            let b = rand(engine, &[&v], &[&v], 2);
            let x = rand(engine, &[&v], &[&v], 3);
            let y = rand(engine, &[&v], &[&v, &v], 4);
            let psi = rand(engine, &[&v], &[&v, &v], 5);
            let h = rand(engine, &[&v], &[&v], 6);
            let svd = Svd { u: a.clone() };
            let tup = ((b.clone(),),);

            // `;` on every list.
            same!(
                engine, runtime;
                contract!(engine, [i; k] := a[i; j] * b[j; k]).unwrap(),
                network!([i; k] := a[i; j] * b[j; k]),
                [&a, &b]
            );
            // No `;` on the output, labels separated by spaces.
            let t = same!(
                engine, runtime;
                contract!(engine, [a b c] := x[a; i] * y[i; b c]).unwrap(),
                network!([a b c] := x[a; i] * y[i; b c]),
                [&x, &y]
            );
            assert_eq!((t.codomain_rank(), t.domain_rank()), (3, 0));
            // `conj`, a field chain, and a parenthesized field chain.
            same!(
                engine, runtime;
                contract!(engine, [i; k] := (svd.u)[i; s] * conj(tup.0.0)[k; s]).unwrap(),
                network!([i; k] := (svd.u)[i; s] * conj(tup.0.0)[k; s]),
                [&svd.u, &tup.0.0]
            );
            // `[] :=`: the rank-0 tensor.
            let rank0 = same!(
                engine, runtime;
                contract!(engine, [] := conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]).unwrap(),
                network!([] := conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]),
                [&psi, &h, &psi]
            );
            // No left-hand side: the same rank-0 network, whose scalar is
            // `contract!`'s.
            let scalar: $d =
                contract!(engine, conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]).unwrap();
            let (network, operands) = network!(conj(psi)[p; l, r] * h[p; q] * psi[q; l, r]);
            let before = counts(&runtime);
            let scalar_network = network.contract(engine, &operands).unwrap();
            assert_eq!(counts(&runtime), (before.0 + 1, before.1));
            assert_eq!(scalar_network.scalar(engine).unwrap(), scalar);
            assert_eq!(rank0.rank(), 0);
        }
    };
}

fn u1() -> GradedSpace<U1FusionRule> {
    GradedSpace::try_new(
        std::sync::Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 2),
            (U1Irrep::new(1).unwrap(), 3),
        ],
    )
    .unwrap()
}

forms!(u1_f64_network_matches_contract, f64, u1());
forms!(su2_c64_network_matches_contract, Complex64, su2_leg_2_2_1());
