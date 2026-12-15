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
//! A folded output stage allocates no device temporary.
//!
//! Run with `cargo test -p symtn-network --no-default-features --features
//! cuda,cpu-faer --test integration hetero_network_cuda:: -- --ignored
//! --test-threads=1` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::expert::{cuda_transfer_stats, Device};
use symtn::sector::U1FusionRule;
use symtn::typed::{
    BlockShape, ContractSpec, CpuEngine, CudaDeviceId, CudaEngine, Dest, HeteroEngine, Mixed,
    Runtime, TensorMap,
};
use symtn_network::{
    LabelOrderDenseOptimizer, Network, NetworkExecutionWorkspace, PlannedNetwork, TemporaryLabel,
};

use crate::fixtures::{alternating, at, block_bytes, hetero, moved, G, H};
use crate::legs::u1_leg;
use crate::numerics::assert_slices_close;

type Host = TensorMap<U1FusionRule, f64>;
type Split = TensorMap<U1FusionRule, f64, Mixed<f64>>;

/// `(M, N, P)` of the module doc, and `Q: W ← V` (read as `Q†: V ← W`).
fn operands(cpu: &mut CpuEngine) -> [Host; 4] {
    let runtime = Runtime::new();
    let v = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let w = u1_leg(&[(-1, 4), (0, 1), (1, 1)]);
    let u = u1_leg(&[(-1, 1), (0, 5), (1, 3)]);
    let x = u1_leg(&[(-1, 2), (0, 1), (1, 3)]);
    [
        TensorMap::rand_with_seed(cpu, &runtime, [&v], [&w], 5).unwrap(),
        TensorMap::rand_with_seed(cpu, &runtime, [&w], [&u], 6).unwrap(),
        TensorMap::rand_with_seed(cpu, &runtime, [&u], [&x], 7).unwrap(),
        TensorMap::rand_with_seed(cpu, &runtime, [&w], [&v], 8).unwrap(),
    ]
}

/// The chain of the module doc; `conj` reads its first operand through its
/// adjoint (`Q[k; a]`).
fn chain(conj: bool) -> Network {
    let first = if conj { ["k", "a"] } else { ["a", "k"] };
    Network::new(
        [first, ["k", "b"], ["b", "c"]],
        [conj, false, false],
        [1, 1, 1],
        ["a", "c"],
        Some(1),
    )
    .unwrap()
}

/// The chain planned in the label order (b, k).
fn planned(operands: [&Split; 3]) -> PlannedNetwork {
    chain(false)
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
    tensor.residency().devices().collect()
}

/// Floating terms reaching one entry of the chain `M N P`: a product over
/// the contracted legs `k` (`W`) and `b` (`U`), so at most
/// `dim(W) · dim(U)`.
fn chain_terms(host: &[Host; 4]) -> usize {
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
fn split_p_staging(host: &[Host; 4]) -> (u64, u64) {
    let [m, n, p] = [0, 1, 2].map(|i| block_bytes(&host[i]));
    (n[2] + m[2], p[0] + p[1])
}

/// Everything on the Host: nothing moves and the result lies on the Host.
const ALL_HOST: ([Device; 3], [Device; 3], [Device; 3]) = ([H; 3], [H; 3], [H; 3]);

fn place(
    hx: &mut HeteroEngine,
    host: &[Host; 4],
    rule: ([Device; 3], [Device; 3], [Device; 3]),
) -> [Split; 3] {
    [
        host[0].place(&mut hx.by(at(rule.0))).unwrap(),
        host[1].place(&mut hx.by(at(rule.1))).unwrap(),
        host[2].place(&mut hx.by(at(rule.2))).unwrap(),
    ]
}

/// `Network::contract` on alternating blocks equals the Host network,
/// through a conjugated operand and through the final permutation of a
/// zero-step relabel.
#[test]
#[ignore = "needs CUDA"]
fn mixed_network_matches_host() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let split = host
        .each_ref()
        .map(|tensor| tensor.place(&mut hx.by(alternating)).unwrap());
    for (conj, first) in [(false, 0), (true, 3)] {
        let network = chain(conj);
        let want = network
            .contract(cpu, &[&host[first], &host[1], &host[2]])
            .unwrap();
        let got = network
            .contract(&mut hx, &[&split[first], &split[1], &split[2]])
            .unwrap();
        assert_close(cpu, &got, &want, chain_terms(&host));
    }
    // A permutation: one term per entry.
    let relabel = Network::new([["k", "b"]], [false], [1], ["b", "k"], Some(1)).unwrap();
    let want = relabel.contract(cpu, &[&host[1]]).unwrap();
    let got = relabel.contract(&mut hx, &[&split[1]]).unwrap();
    assert_close(cpu, &got, &want, 1);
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
    let want = chain(false)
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
    let want = chain(false)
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

/// Device allocations of the third of three `run` calls.
fn warm_device_allocs(mut run: impl FnMut()) -> u64 {
    run();
    run();
    let before = cuda_transfer_stats().device_allocs;
    run();
    cuda_transfer_stats().device_allocs - before
}

/// `M·Q` with its output legs swapped (`[k'] ← [a]`, written only by an
/// output transform), into a kept destination with `alpha = 2`, `beta =
/// 1/2`: with operands and destination wholly on the device the output
/// stage folds into the device's share, so a warm call allocates on the
/// device what the same call on `CudaStorage` does (nothing: the core part
/// lives in the engine's contraction scratch).
#[test]
#[ignore = "needs CUDA"]
fn folded_no_device_temporary() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let host = operands(cpu);
    let (m, q) = (&host[0], &host[3]);
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[1],
        domain: &[0],
    };
    let start = m.contract(cpu, q, &spec).unwrap();

    let on_device = |_: BlockShape| G;
    let (mm, mq) = (
        m.place(&mut hx.by(on_device)).unwrap(),
        q.place(&mut hx.by(on_device)).unwrap(),
    );
    let mut mixed_destination = start.place(&mut hx.by(on_device)).unwrap();
    let mixed = warm_device_allocs(|| {
        mm.contract_into(
            &mut hx,
            &mq,
            &spec,
            Dest::scaled(&mut mixed_destination, 2.0, 0.5),
        )
        .unwrap()
    });

    let mut cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let (cm, cq) = (m.place(&mut cuda).unwrap(), q.place(&mut cuda).unwrap());
    let mut cuda_destination = start.place(&mut cuda).unwrap();
    let device = warm_device_allocs(|| {
        cm.contract_into(
            &mut cuda,
            &cq,
            &spec,
            Dest::scaled(&mut cuda_destination, 2.0, 0.5),
        )
        .unwrap()
    });
    assert_eq!(mixed, device);
}
