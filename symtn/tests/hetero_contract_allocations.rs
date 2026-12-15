//! A warm `contract_into` on all-Host `Mixed` payloads whose route has an
//! output transform allocates no payload-sized Host temporary: its core
//! part lives in the route executor's kept scratch, as on `Vec` storage.
//! One thread, a serial CPU engine.
//!
//! Runs without a GPU: `--no-default-features --features cuda,cpu-faer
//! --test serial hetero_contract_allocations::`.
#![cfg(feature = "cuda")]

use symtn::expert::Device;
use symtn::typed::{ContractSpec, CpuEngine, Dest, HeteroEngine, Runtime, TensorMap};

use crate::counting_alloc;
use crate::legs::u1_leg;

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
