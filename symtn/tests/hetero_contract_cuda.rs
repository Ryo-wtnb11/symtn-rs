//! `contract`, `compose` and `contract_into` on Host + CUDA payloads: each
//! coupled sector's GEMM runs where its larger operand block lies (a tie on
//! `lhs`), or where an `_into` destination's block lives when the GEMMs
//! write it; only the operand blocks a device reads from elsewhere move, and
//! a warm call moves nothing else.
//!
//! U(1) blocks run in sector-id order, which is zigzag: sectors 0, -1, 1.
//! The fixture `M: V ← W`, `N: W ← U` with
//! `V = {-1: 2, 0: 3, 1: 2}`, `W = {-1: 4, 0: 1, 1: 1}`,
//! `U = {-1: 1, 0: 5, 1: 3}` has, in block order (0, -1, 1), blocks of
//! `M`: 3×1, 2×4, 2×1 = [3, 8, 2] elements; `N`: 1×5, 4×1, 1×3 = [5, 4, 3];
//! `M ∘ N: V ← U`: 3×5, 2×1, 2×3 = [15, 2, 6]. So the GEMM of sector 0
//! runs with `N`, of sector -1 with `M`, of sector 1 with `N`.
//!
//! Run with `cargo test -p symtn --no-default-features --features
//! cuda,cpu-faer,cgc-gen --test integration hetero_contract_cuda:: --
//! --ignored --test-threads=1` on a CUDA host (two devices for
//! `two_device_sites`).

#![cfg(feature = "cuda")]

use symtn::expert::Device;
use symtn::sector::U1FusionRule;
use symtn::typed::{
    ContractSpec, CpuEngine, CudaDeviceId, CudaEngine, Dest, HeteroEngine, Runtime, TensorMap,
};

use crate::common::cuda_engine;
use crate::fixtures::{alternating, assert_tensors_close, at, block_bytes, hetero, moved, G, H};
use crate::legs::{fz2_u1_legs, u1_leg, zigzag_u1_legs};

/// `lhs[1]` with `rhs[0]`: the composition, as a contraction.
const COMPOSE: ContractSpec<'static> = ContractSpec {
    lhs: &[1],
    rhs: &[0],
    codomain: &[0],
    domain: &[1],
};

/// `(M, N)` of the module doc, on one runtime.
fn pair(cpu: &mut CpuEngine) -> [TensorMap<U1FusionRule, f64>; 2] {
    let runtime = Runtime::new();
    let [v, w, u, _] = zigzag_u1_legs();
    [
        TensorMap::rand_with_seed(cpu, &runtime, [&v], [&w], 5).unwrap(),
        TensorMap::rand_with_seed(cpu, &runtime, [&w], [&u], 6).unwrap(),
    ]
}

/// U(1) `[V, V*] ← [V]`, `V = {-1: 2, 0: 3, 1: 2}`.
fn rank3(cpu: &mut CpuEngine, runtime: &Runtime) -> TensorMap<U1FusionRule, f64> {
    let v = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    TensorMap::rand_with_seed(cpu, runtime, [&v, &v.dual().unwrap()], [&v], 7).unwrap()
}

/// `f[1]` (a codomain leg) with `f†[2]` (the same leg in the domain): a
/// twisted fermionic contraction.
const TWISTED: ContractSpec<'static> = ContractSpec {
    lhs: &[1],
    rhs: &[2],
    codomain: &[0, 2],
    domain: &[1, 3],
};

/// `(H2D, D2H)` bytes of `M` on the device and `N` on the Host: `N`'s
/// block 1 up, `M`'s blocks 0 and 2 down.
fn device_m_staging(
    m: &TensorMap<U1FusionRule, f64>,
    n: &TensorMap<U1FusionRule, f64>,
) -> (u64, u64) {
    let (m, n) = (block_bytes(m), block_bytes(n));
    (n[1], m[0] + m[2])
}

/// The residency matrix of the borrowed core route. Equal residencies move
/// nothing. `M` on the device and `N` on the Host: the Host runs sectors 0
/// and 1 and downloads `M`'s blocks 0 and 2 (3 + 2 elements); the device
/// runs sector -1 and uploads `N`'s block 1 (4 elements), and the result
/// lies on `[H, G, H]`. A tie of sizes would go to `lhs`; none occurs here.
#[test]
#[ignore = "needs CUDA"]
fn larger_operand_wins() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let expected = m.compose(cpu, &n).unwrap();
    let alternating = [H, G, H];
    for (lhs, rhs, result, staged) in [
        ([H; 3], [H; 3], [H; 3], (0, 0)),
        ([G; 3], [G; 3], [G; 3], (0, 0)),
        (alternating, alternating, alternating, (0, 0)),
        ([G; 3], [H; 3], [H, G, H], device_m_staging(&m, &n)),
    ] {
        let mm = m.place(&mut hx.by(at(lhs))).unwrap();
        let mn = n.place(&mut hx.by(at(rhs))).unwrap();
        mm.compose(&mut hx, &mn).unwrap();
        let mut out = None;
        let warm = moved(|| out = Some(mm.compose(&mut hx, &mn).unwrap()));
        let out = out.unwrap();
        assert_eq!(warm, staged, "{lhs:?} · {rhs:?}");
        assert_eq!(out.residency().devices().collect::<Vec<_>>(), result);
        assert_tensors_close!(cpu, out.place(cpu).unwrap(), expected);
    }
}

/// The first call on a fresh engine also uploads the device part's core
/// table; every later call moves exactly the staging (`N`'s block 1 up,
/// `M`'s blocks 0 and 2 down), so the table is reused.
#[test]
#[ignore = "needs CUDA"]
fn warm_moves_staging() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let mm = m.place(&mut hx.by(|_| G)).unwrap();
    let mn = n.place(&mut hx.by(|_| H)).unwrap();
    let cold = moved(|| {
        mm.compose(&mut hx, &mn).unwrap();
    });
    let staging = device_m_staging(&m, &n);
    for _ in 0..2 {
        let warm = moved(|| {
            mm.compose(&mut hx, &mn).unwrap();
        });
        assert_eq!(warm, staging);
    }
    assert!(cold.0 >= staging.0 && cold.1 == staging.1, "{cold:?}");
}

/// An output transform (`U* ← V*`: block `c` of the result reads block `-c`
/// of the core result) on `M` on the device and `N` on the Host: the core
/// result lies on `[H, G, H]` as in the composition, and the result follows
/// it to `[H, H, G]` (result block -1 reads core block 1 on the Host, block
/// 1 reads core block -1 on the device), so only the core's staging moves.
#[test]
#[ignore = "needs CUDA"]
fn output_follows_core() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[1],
        domain: &[0],
    };
    let expected = m.contract(cpu, &n, &spec).unwrap();
    let mm = m.place(&mut hx.by(|_| G)).unwrap();
    let mn = n.place(&mut hx.by(|_| H)).unwrap();
    mm.contract(&mut hx, &mn, &spec).unwrap();
    let mut out = None;
    let warm = moved(|| out = Some(mm.contract(&mut hx, &mn, &spec).unwrap()));
    let out = out.unwrap();
    assert_eq!(warm, device_m_staging(&m, &n));
    assert_eq!(out.residency().devices().collect::<Vec<_>>(), [H, H, G]);
    assert_tensors_close!(cpu, out.place(cpu).unwrap(), expected);
}

/// `contract_into` a destination on `[G, H, H]` keeps it, and each GEMM runs
/// where its destination block lives. With both operands on `[H, G, H]`:
/// the device runs sector 0 and uploads `M`'s and `N`'s block 0 (3 + 5
/// elements); the Host runs sectors -1 and 1 and downloads their block 1
/// (8 + 4 elements).
#[test]
#[ignore = "needs CUDA"]
fn into_keeps_residency() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let start = m.compose(cpu, &n).unwrap().scale(cpu, 3.0).unwrap();
    let mut expected = start.scale(cpu, 1.0).unwrap();
    m.contract_into(cpu, &n, &COMPOSE, Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    let mm = m.place(&mut hx.by(at([H, G, H]))).unwrap();
    let mn = n.place(&mut hx.by(at([H, G, H]))).unwrap();
    let destination_at = at([G, H, H]);
    let mut destination = start.place(&mut hx.by(&destination_at)).unwrap();
    mm.contract_into(
        &mut hx,
        &mn,
        &COMPOSE,
        Dest::scaled(&mut destination, 2.0, 0.5),
    )
    .unwrap();
    let mut destination = start.place(&mut hx.by(&destination_at)).unwrap();
    let warm = moved(|| {
        mm.contract_into(
            &mut hx,
            &mn,
            &COMPOSE,
            Dest::scaled(&mut destination, 2.0, 0.5),
        )
        .unwrap();
    });
    let (mb, nb) = (block_bytes(&m), block_bytes(&n));
    assert_eq!(warm, (mb[0] + nb[0], mb[1] + nb[1]));
    assert_eq!(
        destination.residency().devices().collect::<Vec<_>>(),
        [G, H, H]
    );
    assert_tensors_close!(cpu, destination.place(cpu).unwrap(), expected);
}

/// A copied operand: `N' = transpose(N): U* ← W*` contracted on `W*` with
/// `M`'s `W`, so the planner copies `N'` into `N`'s layout (`W ← U`) and
/// borrows `M`. The GEMMs see the blocks of `M ∘ N`, so sector 0 runs with
/// the copy on the Host, sector -1 with `M` on the device, sector 1 with the
/// copy on the Host: the result lies on `[H, G, H]`. `M` on the device and
/// `N'` on the Host: the Host downloads `M`'s blocks 0 and 2 (3 + 2
/// elements); the device's copy of core block -1 reads `N'`'s block of
/// sector 1 (1×4 elements), uploaded.
#[test]
#[ignore = "needs CUDA"]
fn copied_operand_sites() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let nt = n.transpose(cpu, &[1], &[0]).unwrap();
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[1],
        codomain: &[0],
        domain: &[1],
    };
    let expected = m.contract(cpu, &nt, &spec).unwrap();
    let mm = m.place(&mut hx.by(|_| G)).unwrap();
    let mn = nt.place(&mut hx.by(|_| H)).unwrap();
    mm.contract(&mut hx, &mn, &spec).unwrap();
    let mut out = None;
    let warm = moved(|| out = Some(mm.contract(&mut hx, &mn, &spec).unwrap()));
    let out = out.unwrap();
    let mb = block_bytes(&m);
    // `N'`'s sector-1 block is its block 2 in block order (0, -1, 1).
    assert_eq!(warm, (block_bytes(&nt)[2], mb[0] + mb[2]));
    assert_eq!(out.residency().devices().collect::<Vec<_>>(), [H, G, H]);
    assert_tensors_close!(cpu, out.place(cpu).unwrap(), expected);
}

/// Routes that copy an operand, on operands held whole on the device, move
/// nothing from their second call: the source and output transforms'
/// device state stays resident on the engine. One row per kind of state: a
/// tree source transform, a CopyC output transform, and a twisted tree
/// (source and output transforms with their twist table).
#[test]
#[ignore = "needs CUDA"]
fn copied_transforms_resident() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    macro_rules! warm_moves_nothing {
        ($a:expr, $b:expr, $spec:expr) => {{
            let (ma, mb) = (
                $a.place(&mut hx.by(|_| G)).unwrap(),
                $b.place(&mut hx.by(|_| G)).unwrap(),
            );
            ma.contract(&mut hx, &mb, &$spec).unwrap();
            for _ in 0..2 {
                let warm = moved(|| {
                    ma.contract(&mut hx, &mb, &$spec).unwrap();
                });
                assert_eq!(warm, (0, 0));
            }
        }};
    }
    let runtime = Runtime::new();
    let x = rank3(cpu, &runtime);
    let xa = x.adjoint(cpu).unwrap();
    let spec = |lhs, rhs, codomain, domain| ContractSpec {
        lhs,
        rhs,
        codomain,
        domain,
    };
    let [m, n] = pair(cpu);
    let nt = n.transpose(cpu, &[1], &[0]).unwrap();
    warm_moves_nothing!(m, nt, spec(&[1], &[1], &[0], &[1]));
    warm_moves_nothing!(x, xa, spec(&[0, 1], &[1, 2], &[0], &[1]));
    let (fv, fw) = fz2_u1_legs();
    let f: TensorMap<_, f64> =
        TensorMap::rand_with_seed(cpu, &runtime, [&fv, &fw], [&fv], 9).unwrap();
    let fa = f.adjoint(cpu).unwrap();
    warm_moves_nothing!(f, fa, TWISTED);
}

/// On alternating blocks, owned and `_into` (a destination on the device,
/// so an output transform runs as a second stage), the values equal the
/// Host's. One row per device path the CI matrix
/// (`hetero/tests.rs::contractions_of_a_host_part`) cannot reach: a CopyC
/// route, a Core GEMM reading a lazy adjoint, a DynamicTree with
/// non-abelian recoupling (SU(2)), the twisted fZ2 ⊠ U(1) tree in real and
/// complex kernels, and an SU(3) composition with outer multiplicity.
#[test]
#[ignore = "needs CUDA"]
fn split_matches_host() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    macro_rules! check {
        ($a:expr, $b:expr, $spec:expr) => {{
            let (a, b, spec) = (&$a, &$b, &$spec);
            let (ma, mb) = (
                a.place(&mut hx.by(alternating)).unwrap(),
                b.place(&mut hx.by(alternating)).unwrap(),
            );
            let host = a.contract(cpu, b, spec).unwrap();
            assert_tensors_close!(
                cpu,
                ma.contract(&mut hx, &mb, spec).unwrap().place(cpu).unwrap(),
                host
            );
            let start = host.scale(cpu, 3.0.into()).unwrap();
            let mut expected = start.scale(cpu, 1.0.into()).unwrap();
            a.contract_into(
                cpu,
                b,
                spec,
                Dest::scaled(&mut expected, 2.0.into(), 0.5.into()),
            )
            .unwrap();
            let mut destination = start.place(&mut hx.by(|_| G)).unwrap();
            ma.contract_into(
                &mut hx,
                &mb,
                spec,
                Dest::scaled(&mut destination, 2.0.into(), 0.5.into()),
            )
            .unwrap();
            assert_tensors_close!(cpu, destination.place(cpu).unwrap(), expected);
        }};
    }
    let spec = |lhs, rhs, codomain, domain| ContractSpec {
        lhs,
        rhs,
        codomain,
        domain,
    };

    let runtime = Runtime::new();
    let x = rank3(cpu, &runtime);
    let xa = x.adjoint(cpu).unwrap();
    check!(x, xa, spec(&[2], &[0], &[3, 0], &[1, 2]));
    let mx = x.place(&mut hx.by(alternating)).unwrap();
    let mxa = mx.adjoint(&mut hx).unwrap();
    assert_tensors_close!(
        cpu,
        mx.compose(&mut hx, &mxa).unwrap().place(cpu).unwrap(),
        x.compose(cpu, &xa).unwrap()
    );

    let s = crate::legs::su2_leg(&[(0, 1), (1, 2), (2, 1)]);
    let s: TensorMap<_, f64> =
        TensorMap::rand_with_seed(cpu, &runtime, [&s, &s], [&s], 11).unwrap();
    let sa = s.adjoint(cpu).unwrap();
    check!(s, sa, spec(&[1], &[2], &[0, 3], &[2, 1]));

    let (fv, fw) = fz2_u1_legs();
    let f: TensorMap<_, f64> =
        TensorMap::rand_with_seed(cpu, &runtime, [&fv, &fw], [&fv], 9).unwrap();
    let fa = f.adjoint(cpu).unwrap();
    check!(f, fa, TWISTED);
    let c: TensorMap<_, num_complex::Complex64> =
        TensorMap::rand_with_seed(cpu, &runtime, [&fv, &fw], [&fv], 9).unwrap();
    let ca = c.adjoint(cpu).unwrap();
    check!(c, ca, TWISTED);

    #[cfg(feature = "cgc-gen")]
    {
        let l = crate::su3::su3_leg(1);
        let a: TensorMap<_, f64> =
            TensorMap::rand_with_seed(cpu, &runtime, [&l, &l], [&l], 5).unwrap();
        let b: TensorMap<_, f64> =
            TensorMap::rand_with_seed(cpu, &runtime, [&l], [&l, &l], 6).unwrap();
        check!(a, b, COMPOSE_2);
    }
}

/// `lhs[2]` with `rhs[0]` for a `[L, L] ← [L]` and an `[L] ← [L, L]`.
#[cfg(feature = "cgc-gen")]
const COMPOSE_2: ContractSpec<'static> = ContractSpec {
    lhs: &[2],
    rhs: &[0],
    codomain: &[0, 1],
    domain: &[2, 3],
};

/// A Mixed composition between warm all-device compositions evicts
/// nothing: the all-device call after it still moves nothing.
#[test]
#[ignore = "needs CUDA"]
fn device_entry_survives_mixed_call() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let [m, n] = pair(cpu);
    let (dm, dn) = (
        m.place(hx.cuda_mut(0).unwrap()).unwrap(),
        n.place(hx.cuda_mut(0).unwrap()).unwrap(),
    );
    let mm = m.place(&mut hx.by(at([H, G, H]))).unwrap();
    let mn = n.place(&mut hx.by(at([G, G, H]))).unwrap();
    for _ in 0..2 {
        dm.compose(hx.cuda_mut(0).unwrap(), &dn).unwrap();
    }
    mm.compose(&mut hx, &mn).unwrap();
    let warm = moved(|| {
        dm.compose(hx.cuda_mut(0).unwrap(), &dn).unwrap();
    });
    assert_eq!(warm, (0, 0));
}

/// An operand part another engine owns is refused before anything moves,
/// and an `_into` destination is left untouched.
#[test]
#[ignore = "needs CUDA"]
fn foreign_part_refused() {
    let cpu = &mut CpuEngine::serial();
    let mut owner = hetero();
    let mut other = hetero();
    let [m, n] = pair(cpu);
    let mm = m.place(&mut owner.by(at([H, G, H]))).unwrap();
    let mn = n.place(&mut other.by(|_| H)).unwrap();
    let start = m.compose(cpu, &n).unwrap();
    let mut destination = start.place(&mut other.by(|_| H)).unwrap();
    let mut result = None;
    let moved = moved(|| {
        result = Some((
            mm.compose(&mut other, &mn).map(|_| ()),
            mm.contract_into(&mut other, &mn, &COMPOSE, Dest::overwrite(&mut destination)),
        ));
    });
    let (owned, into) = result.unwrap();
    assert!(matches!(owned, Err(symtn::typed::Error::PlacementMismatch)));
    assert!(matches!(into, Err(symtn::typed::Error::PlacementMismatch)));
    assert_eq!(moved, (0, 0));
    assert_eq!(
        destination.place(cpu).unwrap().dense_data().unwrap(),
        start.dense_data().unwrap()
    );
}

/// Sites over the Host and two devices: `M` on `[G0, G1, H]`, `N` on
/// `[G1, G0, H]`. Sector 0 runs with `N` on G1, sector -1 with `M` on G1,
/// sector 1 with `N` on the Host, so the result lies on `[G1, G1, H]`. G1
/// reads `M`'s block 0 (3 elements) and `N`'s block 1 (4 elements) from G0:
/// each block counts one download and one upload.
#[test]
#[ignore = "needs two CUDA devices"]
fn two_device_sites() {
    let cpu = &mut CpuEngine::serial();
    let second = CudaEngine::open(CudaDeviceId::from_ordinal(1))
        .expect("CUDA device 1 must be available for the two-device suite");
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine(), second]).unwrap();
    let (g0, g1) = (Device::Cuda(0), Device::Cuda(1));
    let [m, n] = pair(cpu);
    let expected = m.compose(cpu, &n).unwrap();
    let mm = m.place(&mut hx.by(at([g0, g1, H]))).unwrap();
    let mn = n.place(&mut hx.by(at([g1, g0, H]))).unwrap();
    mm.compose(&mut hx, &mn).unwrap();
    let mut out = None;
    let warm = moved(|| out = Some(mm.compose(&mut hx, &mn).unwrap()));
    let out = out.unwrap();
    let (mb, nb) = (block_bytes(&m), block_bytes(&n));
    assert_eq!(warm, (mb[0] + nb[1], mb[0] + nb[1]));
    assert_eq!(out.residency().devices().collect::<Vec<_>>(), [g1, g1, H]);
    assert_tensors_close!(cpu, out.place(cpu).unwrap(), expected);
}
