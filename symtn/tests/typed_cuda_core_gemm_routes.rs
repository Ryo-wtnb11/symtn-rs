//! The device contraction core step on every GEMM route: every job in the
//! one grouped launch, every job as its own cuBLAS GEMM, and a split, each
//! against the Host `contract` / `contract_into` of the same public call
//! (within the tolerance of `docs/testing_numerics.md`) in every dtype, for
//! U(1) with lazy-adjoint operands, SU(2), U(1)×SU(2) and fermionic U(1)
//! fixtures, eager and member-batched. Per route: the core step submits one
//! grouped launch and one GEMM per job its rule sends individual, a warm call
//! uploads nothing, and a replay is bit-identical.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration typed_cuda_core_gemm_routes:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use crate::common;
use crate::contract_cases;
use crate::numerics;

use common::{DevicePayload, DeviceRule};
use contract_cases::{
    candidate_core_probes, fermion_u1, fermionic_twist_roles, poisoned_destination,
    product_general, su2_bent, su2_reordered, u1_non_self_dual, Case,
};
use num_complex::{Complex32, Complex64};
use symtn::expert::cuda_transfer_stats;
use symtn::typed::{ContractPlan, Dest, Runtime, StackedTensorMap, TensorMap};
use symtn_dense::cost::CudaGroupedGemmCosts;

/// The core GEMM routes: the device's constants, all grouped, all
/// individual, and a split priced by multiply-adds. Each tile-panel costs
/// 1 ns, one at a time, against a vendor GEMM at 2 ns per 1000 multiply-adds,
/// so a step's small blocks share the launch while its larger ones go to the
/// vendor GEMM. The U(1) probes' core (blocks 4, 4, 13, 6, 9) splits 3
/// grouped, 2 vendor.
fn routes() -> [(&'static str, Option<CudaGroupedGemmCosts>); 4] {
    [
        ("device constants", None),
        ("all grouped", Some(CudaGroupedGemmCosts::ALL_GROUPED)),
        ("all individual", Some(CudaGroupedGemmCosts::ALL_INDIVIDUAL)),
        (
            "split",
            Some(CudaGroupedGemmCosts::new(
                0.0,
                1.0,
                1,
                0.0,
                0.0,
                1.0 / 500.0,
            )),
        ),
    ]
}

std::thread_local! {
    /// Steps of the split route that ran a grouped launch and vendor GEMMs
    /// together: (eager, members).
    static MIXED: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

fn count_mixed(route: &str, members: bool, (grouped, gemms): (u64, u64)) {
    if route == "split" && grouped == 1 && gemms > 0 {
        MIXED.with(|mixed| {
            let (eager, member) = mixed.get();
            mixed.set(if members {
                (eager, member + 1)
            } else {
                (eager + 1, member)
            });
        });
    }
}

/// A CUDA engine on device 0 whose plans split their core GEMMs with `costs`.
fn routed_engine(costs: Option<CudaGroupedGemmCosts>) -> symtn::typed::CudaEngine {
    let mut engine = common::cuda_engine();
    symtn_operations::set_cuda_grouped_gemm_costs(&mut engine, costs);
    engine
}

/// `(grouped launches, individual GEMMs)` of a call.
fn core_submissions<T>(body: impl FnOnce() -> T) -> (T, (u64, u64, u64)) {
    let before = cuda_transfer_stats();
    let value = body();
    let after = cuda_transfer_stats();
    (
        value,
        (
            after.grouped_gemm_launches - before.grouped_gemm_launches,
            after.gemm_calls - before.gemm_calls,
            after.h2d_calls - before.h2d_calls,
        ),
    )
}

/// The submission shape a route promises for one core step whose plan has
/// at least one job: one grouped launch unless every job is individual, and
/// individual GEMMs only on the routes that make any.
fn assert_route(what: &str, route: &str, (grouped, gemms): (u64, u64)) {
    match route {
        "all grouped" => assert_eq!((grouped, gemms), (1, 0), "{what}: one grouped launch"),
        "all individual" => assert!(grouped == 0 && gemms > 0, "{what}: {grouped} {gemms}"),
        _ => assert!(
            grouped <= 1 && grouped + gemms > 0,
            "{what}: {grouped} {gemms}"
        ),
    }
}

fn bits<D: DevicePayload>(values: &[D]) -> Vec<[u64; 2]> {
    values
        .iter()
        .map(|&v| {
            let (re, im) = v.parts();
            [numerics::nan_folded_bits(re), numerics::nan_folded_bits(im)]
        })
        .collect()
}

fn eager<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    route: &str,
    case: &Case<R, D>,
) {
    let host = case.host(engine);
    let spec = case.spec();
    {
        let what = format!("{} {} {route}", case.name, D::NAME);
        let (lhs, rhs) = (case.lhs.place(cuda).unwrap(), case.rhs.place(cuda).unwrap());
        let first = lhs.contract(cuda, &rhs, &spec).unwrap();
        let (second, (grouped, gemms, uploads)) =
            core_submissions(|| lhs.contract(cuda, &rhs, &spec).unwrap());
        assert_route(&what, route, (grouped, gemms));
        count_mixed(route, false, (grouped, gemms));
        assert_eq!(uploads, 0, "{what}: a warm call uploads nothing");
        let (first, second) = (
            first.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
            second
                .place(&mut symtn::typed::CpuEngine::serial())
                .unwrap(),
        );
        numerics::assert_nonzero_slices_close(
            &what,
            first.dense_data().unwrap(),
            host.dense_data().unwrap(),
            case.terms(),
        );
        assert_eq!(
            bits(first.dense_data().unwrap()),
            bits(second.dense_data().unwrap()),
            "{what}: a replay is bit-identical"
        );
        // `contract_into` at beta = 0 over a NaN destination (the core must
        // not read it) and at a complex beta over a filled one.
        let filled = case
            .host(engine)
            .scale(engine, D::entry(0.5, 0.25))
            .unwrap();
        for (label, start, alpha, beta) in [
            (
                "beta 0 poisoned",
                poisoned_destination(engine, case),
                D::entry(1.0, 0.0),
                D::entry(0.0, 0.0),
            ),
            (
                "complex beta",
                filled,
                D::entry(-1.5, 0.5),
                D::entry(0.25, -0.75),
            ),
        ] {
            let mut expected = start.scale(engine, D::entry(1.0, 0.0)).unwrap();
            case.lhs
                .contract_into(
                    engine,
                    &case.rhs,
                    &spec,
                    Dest::scaled(&mut expected, alpha, beta),
                )
                .unwrap();
            let mut destination = start.place(cuda).unwrap();
            lhs.contract_into(
                cuda,
                &rhs,
                &spec,
                Dest::scaled(&mut destination, alpha, beta),
            )
            .unwrap();
            numerics::assert_nonzero_slices_close(
                &format!("{what} into {label}"),
                destination
                    .place(&mut symtn::typed::CpuEngine::serial())
                    .unwrap()
                    .dense_data()
                    .unwrap(),
                expected.dense_data().unwrap(),
                case.terms(),
            );
        }
    }
}

fn members<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    route: &str,
    case: &Case<R, D>,
) {
    let spec = case.spec();
    {
        for count in [1usize, 3] {
            let what = format!("{} {} {route} B={count}", case.name, D::NAME);
            let lhs: Vec<TensorMap<R, D>> = (0..count)
                .map(|i| {
                    case.lhs
                        .scale(engine, D::entry(1.0 + i as f64 / 8.0, i as f64 / 16.0))
                        .unwrap()
                })
                .collect();
            let rhs: Vec<TensorMap<R, D>> = (0..count)
                .map(|i| {
                    case.rhs
                        .scale(engine, D::entry(1.0 - i as f64 / 32.0, 0.0))
                        .unwrap()
                })
                .collect();
            let lhs_stack = StackedTensorMap::pack(&lhs).unwrap().place(cuda).unwrap();
            let rhs_stack = StackedTensorMap::pack(&rhs).unwrap().place(cuda).unwrap();
            let plan = ContractPlan::new(engine, &lhs_stack, &rhs_stack, &spec).unwrap();
            let mut workspace = plan.workspace().unwrap();
            plan.execute(cuda, &lhs_stack, &rhs_stack, &mut workspace)
                .unwrap();
            let (output, (grouped, gemms, uploads)) = core_submissions(|| {
                plan.execute(cuda, &lhs_stack, &rhs_stack, &mut workspace)
                    .unwrap()
                    .place(&mut symtn::typed::CpuEngine::serial())
                    .unwrap()
            });
            assert_route(&what, route, (grouped, gemms));
            count_mixed(route, true, (grouped, gemms));
            assert_eq!(uploads, 0, "{what}: a warm call uploads nothing");
            for (i, (l, r)) in lhs.iter().zip(&rhs).enumerate() {
                let expected = l.contract(engine, r, &spec).unwrap();
                numerics::assert_nonzero_slices_close(
                    &format!("{what} member {i}"),
                    output.member(engine, i).unwrap().dense_data().unwrap(),
                    expected.dense_data().unwrap(),
                    case.terms(),
                );
            }
        }
    }
}

fn every_fixture<D: DevicePayload>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    route: &str,
) {
    let runtime = Runtime::new();
    // C*: owned operands; L*: a lazy-adjoint operand read with the adjoint op.
    for (case, _) in candidate_core_probes::<_, D>(engine, &runtime, &u1_non_self_dual()) {
        eager(engine, cuda, route, &case);
        if case.name.starts_with('C') {
            members(engine, cuda, route, &case);
        }
    }
    let case = su2_reordered::<D>(engine, &runtime);
    eager(engine, cuda, route, &case);
    let case = su2_bent::<D>(engine, &runtime);
    eager(engine, cuda, route, &case);
    let case = product_general::<D>(engine, &runtime);
    eager(engine, cuda, route, &case);
    for case in fermionic_twist_roles::<_, D>(
        engine,
        &runtime,
        &fermion_u1(),
        ["fA", "fcanonical", "fB", "fboth"],
        71,
    ) {
        eager(engine, cuda, route, &case);
    }
}

/// Every dtype runs on one engine per route, so a prepared table keyed
/// without its dtype would be replayed for another payload: the lazy-adjoint
/// cases (conjugating only a complex payload) and the fermionic signs (stored
/// in the payload's real lane) would then disagree with the Host.
#[test]
#[ignore = "requires a real CUDA device"]
fn every_core_gemm_route_matches_the_host_in_every_dtype() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    for (route, costs) in routes() {
        let cuda = &mut routed_engine(costs);
        every_fixture::<f64>(engine, cuda, route);
        every_fixture::<Complex64>(engine, cuda, route);
        every_fixture::<f32>(engine, cuda, route);
        every_fixture::<Complex32>(engine, cuda, route);
    }
    let (eager, members) = MIXED.with(std::cell::Cell::get);
    assert!(
        eager > 0 && members > 0,
        "the split route ran a grouped launch and vendor GEMMs in one step: eager {eager}, members {members}"
    );
}

/// `scratch::trim` releases the engine's prepared core GEMM tables with the
/// rest of its device state: nothing stays retained, and the next call
/// prepares and uploads exactly what the first call on a trimmed engine did,
/// the table included.
#[test]
#[ignore = "requires a real CUDA device"]
fn trim_releases_the_core_gemm_tables() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut common::cuda_engine();
    let runtime = Runtime::new();
    let (case, _) = candidate_core_probes::<_, f64>(engine, &runtime, &u1_non_self_dual())
        .into_iter()
        .next()
        .unwrap();
    let (lhs, rhs) = (case.lhs.place(cuda).unwrap(), case.rhs.place(cuda).unwrap());
    let uploads = |cuda: &mut dyn symtn::typed::Engine| {
        let before = cuda_transfer_stats();
        drop(lhs.contract(cuda, &rhs, &case.spec()).unwrap());
        let after = cuda_transfer_stats();
        (
            after.h2d_calls - before.h2d_calls,
            after.h2d_bytes - before.h2d_bytes,
            after.grouped_gemm_launches - before.grouped_gemm_launches,
        )
    };
    symtn::scratch::trim(cuda);
    let cold = uploads(cuda);
    assert_eq!(cold.2, 1, "the core step is one grouped launch");
    assert!(cold.0 >= 1, "the first call uploads its table: {cold:?}");
    assert_eq!(uploads(cuda).0, 0, "a warm call uploads nothing");
    assert!(symtn::scratch::engine_stats(cuda).retained_bytes > 0);
    symtn::scratch::trim(cuda);
    assert_eq!(symtn::scratch::engine_stats(cuda).retained_bytes, 0);
    assert_eq!(uploads(cuda), cold, "the trimmed table is prepared again");
}
