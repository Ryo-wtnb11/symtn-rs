//! Networks of Host + CUDA payloads: each step runs where the eager
//! contraction places it, and a step destination kept from an earlier call
//! is reused only for operands on the residencies it was made from, so an
//! intermediate's residency never depends on the workspace's history.
//!
//! U(1) blocks run in sector-id order, which is zigzag: sectors 0, -1, 1.
//! The fixture `M: V ← W`, `N: W ← U`, `P: U ← X` with
//! `V = {-1: 2, 0: 3, 1: 2}`, `W = {-1: 4, 0: 1, 1: 1}`,
//! `U = {-1: 1, 0: 5, 1: 3}`, `X = {-1: 2, 0: 1, 1: 3}` has, in block order
//! (0, -1, 1), blocks of `M`: [3, 8, 2] elements; `N`: [5, 4, 3];
//! `P`: [5, 2, 9]. The chain `[a; c] = M[a; k] N[k; b] P[b; c]`, planned in
//! the label order (b, k), composes `S = N ∘ P` (blocks [1, 8, 3]) first,
//! then `M ∘ S`. Each GEMM runs where its larger operand block lies, a tie
//! on the step's `lhs`: step 1 runs sectors 0 and -1 with `N`, sector 1
//! with `P`; step 2 runs sectors 0 and -1 with `M`, sector 1 with `S`.
//!
//! That a network on `Mixed` payloads equals the Host network, also through
//! a conjugated operand and a final permutation, is the CI test
//! `typed_replay_tests::mixed_host::host_mixed_network_matches_host`; the
//! split contraction and transform paths those reach are the symtn device
//! tests'. Here the values are checked on the split intermediates.
//!
//! Run with `cargo test -p symtn-network --no-default-features --features
//! cuda,cpu-faer --test integration hetero_network_cuda:: -- --ignored
//! --test-threads=1` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::sector::U1;
use symtn::{CpuEngine, Dest, Device, HeteroEngine, Mixed, Tensor};
use symtn_network::{
    plan_cache, LabelOrderDenseOptimizer, Network, NetworkExecutionWorkspace, PlannedNetwork,
    TemporaryLabel,
};

use crate::fixtures::{at, block_bytes, hetero, moved, G, H};
use crate::legs::zigzag_u1_legs;
use crate::numerics::assert_slices_close;

type Host = Tensor<U1, f64>;
type Split = Tensor<U1, f64, Mixed<f64>>;

/// `(M, N, P)` of the module doc.
fn operands(cpu: &mut CpuEngine) -> [Host; 3] {
    let [v, w, u, x] = zigzag_u1_legs();
    [
        Tensor::rand_with_seed(cpu, [&v], [&w], 5).unwrap(),
        Tensor::rand_with_seed(cpu, [&w], [&u], 6).unwrap(),
        Tensor::rand_with_seed(cpu, [&u], [&x], 7).unwrap(),
    ]
}

/// The chain of the module doc.
fn chain() -> Network {
    Network::new(
        [["a", "k"], ["k", "b"], ["b", "c"]],
        [false, false, false],
        [1, 1, 1],
        ["a", "c"],
        Some(1),
    )
    .unwrap()
}

/// The chain planned in the label order (b, k).
fn planned(operands: [&Split; 3]) -> PlannedNetwork {
    chain()
        .plan(
            &operands,
            &LabelOrderDenseOptimizer::new(vec![
                TemporaryLabel::from("b"),
                TemporaryLabel::from("k"),
            ]),
        )
        .unwrap()
}

fn devices(tensor: &Split) -> Vec<Device> {
    tensor.residency().devices().to_vec()
}

/// Floating terms reaching one entry of the chain `M N P`: a product over
/// the contracted legs `k` (`W`) and `b` (`U`), so at most
/// `dim(W) · dim(U)`.
fn chain_terms(host: &[Host; 3]) -> usize {
    let dim = |tensor: &Host| tensor.domain()[0].dim().unwrap() as usize;
    dim(&host[0]) * dim(&host[1])
}

/// `got` equals `want` on the same spaces, each entry within the workspace
/// tolerance of `terms` floating terms.
fn assert_close(cpu: &mut CpuEngine, got: &Split, want: &Host, terms: usize) {
    let got = got.place(cpu).unwrap();
    assert_eq!(got.codomain(), want.codomain());
    assert_eq!(got.domain(), want.domain());
    assert_slices_close(
        "network",
        got.dense_data().unwrap(),
        want.dense_data().unwrap(),
        terms,
    );
}

/// `M`, `N` on the Host and `P` on the device. Step 1 runs sectors 0 and -1
/// on the Host, downloading `P`'s blocks 0 and -1 (5 + 2 elements), and
/// sector 1 on the device, uploading `N`'s block 1 (3), so `S` lies on
/// `[H, H, G]`. Step 2 runs sectors 0 and -1 on the Host and sector 1 on the
/// device, uploading `M`'s block 1 (2): the result lies on `[H, H, G]`.
const SPLIT_P: ([Device; 3], [Device; 3], [Device; 3]) = ([H; 3], [H; 3], [G; 3]);
const SPLIT_P_RESULT: [Device; 3] = [H, H, G];

/// `(H2D, D2H)` bytes of a `SPLIT_P` call: `N`'s and `M`'s sector-1 blocks
/// (block 2 in block order) up, `P`'s blocks 0 and 1 down.
fn split_p_staging(host: &[Host; 3]) -> (u64, u64) {
    let [m, n, p] = [0, 1, 2].map(|i| block_bytes(&host[i]));
    (n[2] + m[2], p[0] + p[1])
}

/// Everything on the Host: nothing moves and the result lies on the Host.
const ALL_HOST: ([Device; 3], [Device; 3], [Device; 3]) = ([H; 3], [H; 3], [H; 3]);

fn place(
    hx: &mut HeteroEngine,
    host: &[Host; 3],
    rule: ([Device; 3], [Device; 3], [Device; 3]),
) -> [Split; 3] {
    [
        host[0].place(&mut hx.by(at(rule.0))).unwrap(),
        host[1].place(&mut hx.by(at(rule.1))).unwrap(),
        host[2].place(&mut hx.by(at(rule.2))).unwrap(),
    ]
}

/// With unchanged residencies, calls after the first two (which also upload
/// the device parts' core tables, owned and overwriting) move exactly the
/// staging of `SPLIT_P`, and the result lies where the owned rule puts it.
#[test]
#[ignore = "needs CUDA"]
fn warm_moves_staging() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let split = place(&mut hx, &host, SPLIT_P);
    let refs = [&split[0], &split[1], &split[2]];
    let planned = planned(refs);
    let mut workspace = NetworkExecutionWorkspace::default();
    for _ in 0..2 {
        planned.execute(&mut hx, &refs, &mut workspace).unwrap();
    }
    for _ in 0..2 {
        let mut out = None;
        let warm = moved(|| out = Some(planned.execute(&mut hx, &refs, &mut workspace).unwrap()));
        assert_eq!(warm, split_p_staging(&host));
        assert_eq!(devices(&out.unwrap()), SPLIT_P_RESULT);
    }
}

/// After an all-Host call kept `S` on the Host, moving `P` to the device
/// drops that destination: step 1 runs owned and `S` follows `P`'s block 1
/// to the device, so the call moves `SPLIT_P`'s staging and the result lies
/// on `[H, H, G]`. Kept, step 1 would download all of `P` (16 elements) and
/// the result would stay on the Host.
#[test]
#[ignore = "needs CUDA"]
fn parked_dropped_on_change() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let all_host = place(&mut hx, &host, ALL_HOST);
    let split = place(&mut hx, &host, SPLIT_P);
    let (host_refs, split_refs) = (
        [&all_host[0], &all_host[1], &all_host[2]],
        [&split[0], &split[1], &split[2]],
    );
    let planned = planned(split_refs);
    // Owned steps of `SPLIT_P` once, so their device tables are resident.
    planned
        .execute(
            &mut hx,
            &split_refs,
            &mut NetworkExecutionWorkspace::default(),
        )
        .unwrap();
    let mut workspace = NetworkExecutionWorkspace::default();
    planned
        .execute(&mut hx, &host_refs, &mut workspace)
        .unwrap();
    let mut out = None;
    let changed = moved(|| {
        out = Some(
            planned
                .execute(&mut hx, &split_refs, &mut workspace)
                .unwrap(),
        )
    });
    let out = out.unwrap();
    assert_eq!(changed, split_p_staging(&host));
    assert_eq!(devices(&out), SPLIT_P_RESULT);
    let want = chain()
        .contract(cpu, &[&host[0], &host[1], &host[2]])
        .unwrap();
    assert_close(cpu, &out, &want, chain_terms(&host));
}

/// Over the history all-Host, `SPLIT_P`, all-Host, `SPLIT_P` on one
/// workspace, every call has the result residency, values and transfers
/// of the same call on a fresh workspace.
#[test]
#[ignore = "needs CUDA"]
fn intermediates_deterministic() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let want = chain()
        .contract(cpu, &[&host[0], &host[1], &host[2]])
        .unwrap();
    let all_host = place(&mut hx, &host, ALL_HOST);
    let split = place(&mut hx, &host, SPLIT_P);
    let cases = [
        ([&all_host[0], &all_host[1], &all_host[2]], [H; 3], (0, 0)),
        (
            [&split[0], &split[1], &split[2]],
            SPLIT_P_RESULT,
            split_p_staging(&host),
        ),
    ];
    let planned = planned(cases[1].0);
    for (refs, _, _) in &cases {
        planned
            .execute(&mut hx, refs, &mut NetworkExecutionWorkspace::default())
            .unwrap();
    }
    let mut workspace = NetworkExecutionWorkspace::default();
    for (refs, result, staging) in [&cases[0], &cases[1], &cases[0], &cases[1]] {
        let mut fresh = None;
        let fresh_moved = moved(|| {
            fresh = Some(
                planned
                    .execute(&mut hx, refs, &mut NetworkExecutionWorkspace::default())
                    .unwrap(),
            )
        });
        let mut out = None;
        let history_moved =
            moved(|| out = Some(planned.execute(&mut hx, refs, &mut workspace).unwrap()));
        let (fresh, out) = (fresh.unwrap(), out.unwrap());
        assert_eq!(fresh_moved, *staging);
        assert_eq!(history_moved, *staging);
        assert_eq!(devices(&fresh), result);
        assert_eq!(devices(&out), result);
        assert_close(cpu, &out, &want, chain_terms(&host));
    }
}

/// `Network::contract_into` on CUDA payloads and on split `Mixed` ones, whose
/// destination keeps its residency.
#[test]
#[ignore = "needs CUDA"]
fn destination_matches_host() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let want = chain()
        .contract(cpu, &[&host[0], &host[1], &host[2]])
        .unwrap();
    let terms = chain_terms(&host);

    let split = place(&mut hx, &host, SPLIT_P);
    let mut out = want.place(&mut hx.by(at(SPLIT_P_RESULT))).unwrap();
    chain()
        .contract_into(
            &mut hx,
            &[&split[0], &split[1], &split[2]],
            Dest::scaled(&mut out, 2.0, -1.0),
        )
        .unwrap();
    assert_eq!(devices(&out), SPLIT_P_RESULT);
    assert_close(cpu, &out, &want, terms);

    let cuda = hx.cuda_mut(0).unwrap();
    let device = host.each_ref().map(|tensor| tensor.place(cuda).unwrap());
    let mut out = want.place(cuda).unwrap();
    chain()
        .contract_into(
            cuda,
            &[&device[0], &device[1], &device[2]],
            Dest::scaled(&mut out, 2.0, -1.0),
        )
        .unwrap();
    assert_slices_close(
        "CUDA destination",
        out.place(cpu).unwrap().dense_data().unwrap(),
        want.dense_data().unwrap(),
        terms,
    );
}

/// A CUDA-payload call on a `HeteroEngine` keeps its workspace in the CUDA
/// engine of its device, not in the CPU engine, and trimming the CUDA engine
/// releases it; a Host call on the same context keeps its own in the CPU
/// engine.
#[test]
#[ignore = "needs CUDA"]
fn workspace_kept_by_payload_engine() {
    let mut hx = hetero();
    let host = operands(hx.cpu_mut());
    let device = [0, 1, 2].map(|i| host[i].place(hx.cuda_mut(0).unwrap()).unwrap());
    let idle = |hx: &mut HeteroEngine| {
        (
            plan_cache::workspace_stats(hx.cpu_mut()).idle_workspaces,
            plan_cache::workspace_stats(hx.cuda_mut(0).unwrap()).idle_workspaces,
        )
    };
    let network = chain();
    for _ in 0..2 {
        network
            .contract(&mut hx, &[&device[0], &device[1], &device[2]])
            .unwrap();
    }
    assert_eq!(idle(&mut hx), (0, 1));
    let cuda = hx.cuda_mut(0).unwrap();
    assert_eq!(plan_cache::workspace_stats(&mut *cuda).workspace_reuses, 1);

    network
        .contract(&mut hx, &[&host[0], &host[1], &host[2]])
        .unwrap();
    assert_eq!(idle(&mut hx), (1, 1));

    let cuda = hx.cuda_mut(0).unwrap();
    symtn::scratch::trim(&mut *cuda);
    assert_eq!(symtn::scratch::engine_stats(cuda).retained_bytes, 0);
    assert_eq!(idle(&mut hx), (1, 0));
}
