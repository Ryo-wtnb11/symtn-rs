//! A warm `contract_into` on `Mixed` payloads whose route has an output
//! transform allocates no payload-sized temporary: its core part lives in
//! the route executor's kept scratch, as on `Vec` (Host) or `CudaStorage`
//! (device) storage. One thread, a serial CPU engine.
//!
//! The Host test runs without a GPU: `--no-default-features --features
//! cuda,cpu-faer --test serial hetero_contract_allocations::`; the device
//! test is ignored without CUDA.
#![cfg(feature = "cuda")]

use symtn::expert::Device;
use symtn::typed::{
    ContractSpec, CpuEngine, CudaDeviceId, CudaEngine, Dest, HeteroEngine, Runtime, TensorMap,
};

use crate::counting_alloc;
use crate::fixtures::{assert_tensors_close, counted, hetero, G};
use crate::legs::{u1_leg, zigzag_u1_legs};

/// Bytes the second of two `contract_into` calls allocates for
/// `X·X` over `[v, v] ← [v, v]` with every sector of degeneracy `d` and a
/// permuted output, which only an output transform writes.
fn warm_bytes(d: usize) -> u64 {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), []).unwrap();
    let v = u1_leg(&[(-1, d), (0, d), (1, d)]);
    let x =
        TensorMap::<_, f64>::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 3).unwrap();
    let spec = ContractSpec {
        lhs: &[3, 2],
        rhs: &[1, 0],
        codomain: &[1, 0],
        domain: &[3, 2],
    };
    let host = |_| Device::Host;
    let mx = x.place(&mut hx.by(host)).unwrap();
    let mut destination = x
        .contract(cpu, &x, &spec)
        .unwrap()
        .place(&mut hx.by(host))
        .unwrap();
    let mut call = |hx: &mut HeteroEngine| {
        mx.contract_into(hx, &mx, &spec, Dest::scaled(&mut destination, 2.0, 0.5))
            .unwrap()
    };
    call(&mut hx);
    counting_alloc::measure(|| call(&mut hx)).1.bytes
}

/// The warm call's allocations are metadata of the sector structure, which
/// both degeneracies share, not payload: a per-call core temporary would
/// grow 16-fold from `d = 2` to `d = 8`.
#[test]
fn mixed_output_route_no_temporary() {
    let _serial = counting_alloc::serial();
    let (small, large) = (warm_bytes(2), warm_bytes(8));
    assert_eq!(small, large, "warm bytes at d = 2 and d = 8");
}

/// Device allocations of the third of three `run` calls.
fn warm_device_allocs(mut run: impl FnMut()) -> u64 {
    run();
    run();
    counted(run).device_allocs
}

/// `M·N` for `M: V ← W`, `N: W ← U` written as `U* ← V*`, which only an
/// output transform (a CopyC permute) writes, into a kept destination with
/// `alpha = 2`, `beta = 1/2`: with operands and destination wholly on the
/// device the output stage folds into the device's share, so a warm call
/// allocates on the device what the same call on `CudaStorage` does
/// (nothing: the core part lives in the engine's contraction scratch), and
/// the folded result equals the Host's.
#[test]
#[ignore = "needs CUDA"]
fn folded_no_device_temporary() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let runtime = Runtime::new();
    let [v, w, u, _] = zigzag_u1_legs();
    let m: TensorMap<_, f64> = TensorMap::rand_with_seed(cpu, &runtime, [&v], [&w], 5).unwrap();
    let n: TensorMap<_, f64> = TensorMap::rand_with_seed(cpu, &runtime, [&w], [&u], 6).unwrap();
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[1],
        domain: &[0],
    };
    let start = m.contract(cpu, &n, &spec).unwrap();

    let (mm, mn) = (
        m.place(&mut hx.by(|_| G)).unwrap(),
        n.place(&mut hx.by(|_| G)).unwrap(),
    );
    let mut mixed_destination = start.place(&mut hx.by(|_| G)).unwrap();
    let mixed = warm_device_allocs(|| {
        mm.contract_into(
            &mut hx,
            &mn,
            &spec,
            Dest::scaled(&mut mixed_destination, 2.0, 0.5),
        )
        .unwrap()
    });

    let mut cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let (cm, cn) = (m.place(&mut cuda).unwrap(), n.place(&mut cuda).unwrap());
    let mut cuda_destination = start.place(&mut cuda).unwrap();
    let device = warm_device_allocs(|| {
        cm.contract_into(
            &mut cuda,
            &cn,
            &spec,
            Dest::scaled(&mut cuda_destination, 2.0, 0.5),
        )
        .unwrap()
    });
    assert_eq!(mixed, device);

    // `warm_device_allocs` made three calls from `start`.
    let mut expected = start.scale(cpu, 1.0).unwrap();
    for _ in 0..3 {
        m.contract_into(cpu, &n, &spec, Dest::scaled(&mut expected, 2.0, 0.5))
            .unwrap();
    }
    assert_tensors_close!(cpu, mixed_destination.place(cpu).unwrap(), expected);
}
