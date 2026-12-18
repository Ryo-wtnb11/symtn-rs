//! What: a warm network contraction allocates no route scratch on the
//! caller's engine. `a[x; c] · b[c; y, z, u]` runs first and its result
//! leaves in the orientation its consumer `t[y, z; w]` reads, a split move
//! (TensorKit `copyC`): that step's temporary is the one intermediate-sized
//! scratch. Cached `Network::contract` and planned `PlannedNetwork::execute`
//! both reach the eager contraction with the caller's engine, so the engine
//! keeps it; the intermediate itself is reused by the plan cache's pool or
//! the caller's workspace.

use std::sync::Arc;

use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, GradedSpace, Runtime, TensorMap};
use symtn_network::{GreedyDenseOptimizer, Network, NetworkExecutionWorkspace, PlannedNetwork};

use crate::counting_alloc;
use crate::network_fixtures::{heff_network, heff_u1, PathOrder, HEFF_OPERANDS};
use crate::network_support::{net, op};

#[test]
fn warm_network_contract_allocates_no_route_scratch() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut CpuEngine::serial();
    let space =
        |n| GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), n)]).unwrap();
    let (x, c, y, z, u, w) = (
        space(7),
        space(11),
        space(13),
        space(17),
        space(19),
        space(23),
    );
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&x], [&c], 1).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&c], [&y, &z, &u], 2).unwrap();
    let t = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&y, &z], [&w], 3).unwrap();
    let intermediate = 7 * 13 * 17 * 19 * size_of::<f64>();
    let network = || {
        net(
            &[
                op(&["x"], &["c"]),
                op(&["c"], &["y", "z", "u"]),
                op(&["y", "z"], &["w"]),
            ],
            &["x", "u"],
            &["w"],
        )
    };
    let tensors = [&a, &b, &t];
    let intermediate_allocs = |f: &mut dyn FnMut()| {
        counting_alloc::measure_matching(intermediate..=intermediate, f)
            .1
            .matched_calls
    };

    let cached = |engine: &mut CpuEngine| drop(network().contract(engine, &tensors).unwrap());
    for _ in 0..2 {
        cached(engine);
    }
    symtn::scratch::trim(engine);
    assert!(
        intermediate_allocs(&mut || cached(engine)) >= 1,
        "cached: cold"
    );
    assert_eq!(
        intermediate_allocs(&mut || cached(engine)),
        0,
        "cached: warm"
    );

    let planned = network().plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let mut workspace = NetworkExecutionWorkspace::default();
    let mut execute =
        |engine: &mut CpuEngine| drop(planned.execute(engine, &tensors, &mut workspace).unwrap());
    for _ in 0..2 {
        execute(engine);
    }
    symtn::scratch::trim(engine);
    assert!(
        intermediate_allocs(&mut || execute(engine)) >= 1,
        "planned: cold"
    );
    assert_eq!(
        intermediate_allocs(&mut || execute(engine)),
        0,
        "planned: warm"
    );
}

/// What: one lane keeps one core destination, so the engine retains the
/// larger of the routes' destinations, not their sum. `heff` in the
/// sequential order `S` runs DynamicTree steps only; the order `Q` joins
/// `M·M` and `GL·θ` through a CopyC step between DynamicTree steps. After
/// `S`, `Q` adds less than its CopyC temporary to the engine's ledger (a
/// second core destination would add all of it), and warm `Q` calls neither
/// drop nor rebuild the lease: the ledger stays put and no call allocates
/// anything temporary-sized.
#[test]
fn warm_mixed_route_network_allocates_no_step_scratch() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut CpuEngine::serial();
    let full = heff_u1(engine, &runtime, 16, false);
    let tensors = HEFF_OPERANDS.map(|i| &full[i]);
    let network = heff_network();
    let sequential = network
        .plan(&tensors, &PathOrder(vec![(0, 4), (5, 1), (6, 2), (7, 3)]))
        .unwrap();
    let mixed = network
        .plan(&tensors, &PathOrder(vec![(1, 2), (0, 4), (6, 5), (7, 3)]))
        .unwrap();
    let mut workspace = NetworkExecutionWorkspace::default();
    let mut execute = |engine: &mut CpuEngine, planned: &PlannedNetwork| {
        drop(planned.execute(engine, &tensors, &mut workspace).unwrap())
    };
    // `Q`'s CopyC step writes the join `GL·M·M·θ` into its temporary.
    let join = Network::new(
        [
            vec!["a'", "w1", "a"],
            vec!["s1'", "w2", "w1", "s1"],
            vec!["s2'", "w3", "w2", "s2"],
            vec!["a", "s1", "s2", "b"],
        ],
        [false; 4],
        [2, 2, 2, 3],
        ["a'", "s1'", "s2'", "w3", "b"],
        Some(3),
    )
    .unwrap()
    .contract(engine, &[&full[0], &full[1], &full[1], &full[3]])
    .unwrap();
    // The join's payload is the CopyC destination's size only because U(1)
    // is abelian: any split of its legs holds the same elements.
    let temporary = size_of_val(join.dense_data().unwrap());

    symtn::scratch::trim(engine);
    execute(engine, &sequential);
    let dynamic_only = symtn::scratch::engine_stats(engine).retained_bytes;
    execute(engine, &mixed);
    let warm = symtn::scratch::engine_stats(engine).retained_bytes;
    assert!(
        warm < dynamic_only + temporary,
        "max, not sum: {warm} >= {dynamic_only} + {temporary}"
    );
    let stats = symtn::scratch::engine_stats(engine);
    for call in 0..3 {
        let ((), allocs) =
            counting_alloc::measure_matching(temporary..=usize::MAX, || execute(engine, &mixed));
        assert_eq!(allocs.matched_calls, 0, "call {call}: {allocs:?}");
        assert_eq!(
            symtn::scratch::engine_stats(engine).retained_bytes,
            warm,
            "call {call}"
        );
    }
    // No step went cold, shed or was dropped.
    assert_eq!(symtn::scratch::engine_stats(engine), stats);
}
