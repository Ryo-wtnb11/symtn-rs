//! A device operation runs on the caller's CUDA engine and on nothing else.
//!
//! - A CPU engine handed to a device operation is refused with a typed error
//!   before any transfer, and the device destination keeps its bits.
//! - A tensor owned by another CUDA engine, even one on the same device
//!   ordinal, is refused the same way: engines are separate allocation
//!   domains, and nothing moves a buffer between them implicitly.
//! - A CUDA engine handed to a Host contraction, permutation or value
//!   operation is refused; there is no device fallback for Host payloads,
//!   and the CUDA engine's serial Host token covers structural metadata
//!   only.
//! - A prepared EIGH workspace follows the engine of each call: an output it
//!   retained for one engine is dropped, not reused, on another.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration cuda_engine_ownership:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::sector::charge;
use symtn::Dest;

use symtn::expert::cuda_transfer_stats;
use symtn::sector::U1FusionRule;
use symtn::{
    ContractSpec, CpuEngine, CudaStorage, Direction, Engine, GradedSpace, StackedTensorMap,
    TensorMap,
};

use crate::prepared::{members, u1_legs};

type Host = TensorMap<U1FusionRule, f64>;
type Device = TensorMap<U1FusionRule, f64, CudaStorage<f64>>;

const SPEC: ContractSpec<'static> = ContractSpec::new(&[1], &[0], &[0], &[1]);

fn fixture(engine: &mut dyn Engine, salt: f64) -> Host {
    let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 3)]).unwrap();
    TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, index| {
        salt + (index[0] + 2 * index[1]) as f64
    })
    .unwrap()
}

fn bits(tensor: &Device) -> Vec<u64> {
    let host = tensor.place(&mut CpuEngine::serial()).unwrap();
    host.dense_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Every operation on `tensor` that returns a clone without device work: an
/// identity permute, transpose, braid or repartition, and an empty or
/// bosonic (unit) twist.
fn assert_shortcuts_refused(engine: &mut dyn Engine, tensor: &Device) {
    assert!(tensor.permute(engine, &[0], &[1]).is_err());
    assert!(tensor.transpose(engine, &[0], &[1]).is_err());
    assert!(tensor.braid(engine, &[0], &[1], &[0, 1]).is_err());
    assert!(tensor.repartition(engine, 1).is_err());
    assert!(tensor.twist(engine, &[], Direction::Forward).is_err());
    assert!(tensor.twist(engine, &[0, 1], Direction::Inverse).is_err());
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_cpu_engine_is_refused_on_device_tensors_before_any_transfer() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let lhs = fixture(engine, 1.0).place(cuda).unwrap();
    let rhs = fixture(engine, 2.0).place(cuda).unwrap();
    let mut destination = fixture(engine, 3.0).place(cuda).unwrap();
    let before = bits(&destination);

    let stats = cuda_transfer_stats();
    assert!(lhs.contract(engine, &rhs, SPEC).is_err());
    assert!(lhs
        .contract_into(engine, &rhs, SPEC, Dest::overwrite(&mut destination))
        .is_err());
    assert!(lhs.norm(engine).is_err());
    assert_shortcuts_refused(engine, &lhs);
    assert_eq!(cuda_transfer_stats(), stats, "nothing reached the device");
    assert_eq!(bits(&destination), before);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_tensor_of_another_engine_on_the_same_device_is_refused_before_any_transfer() {
    let engine = &mut CpuEngine::serial();
    let first = &mut crate::common::cuda_engine();
    let second = &mut crate::common::cuda_engine();
    let lhs = fixture(engine, 1.0).place(first).unwrap();
    let rhs = fixture(engine, 2.0).place(first).unwrap();
    let mut destination = fixture(engine, 3.0).place(first).unwrap();
    let before = bits(&destination);

    let stats = cuda_transfer_stats();
    // Every returning entry is refused before it uploads its output.
    assert!(lhs.contract(second, &rhs, SPEC).is_err());
    assert!(lhs.compose(second, &rhs).is_err());
    assert!(lhs.zeros_like(second).is_err());
    assert!(lhs.scale(second, 2.0).is_err());
    assert!(lhs.axpby(second, 2.0, &rhs, -3.0).is_err());
    assert!(lhs.permute(second, &[1], &[0]).is_err());
    // Short circuits that return a clone are refused the same way.
    assert_shortcuts_refused(second, &lhs);
    assert!(lhs.norm(second).is_err());
    assert!(lhs.inner(second, &rhs).is_err());
    assert!(lhs
        .contract_into(second, &rhs, SPEC, Dest::overwrite(&mut destination))
        .is_err());
    assert!(lhs
        .axpby_into(second, Dest::accumulate(&mut destination))
        .is_err());
    assert!(lhs.place(second).is_err());
    assert_eq!(
        cuda_transfer_stats(),
        stats,
        "nothing reached either engine"
    );
    assert_eq!(bits(&destination), before);
    // The owning engine still runs the same call.
    assert!(lhs.contract(first, &rhs, SPEC).is_ok());
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_cuda_engine_is_refused_on_host_contractions() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let lhs = fixture(engine, 1.0);
    let rhs = fixture(engine, 2.0);
    let mut destination = fixture(engine, 3.0);
    let before = destination.dense_data().unwrap().to_vec();
    assert!(lhs.contract(cuda, &rhs, SPEC).is_err());
    assert!(lhs
        .contract_into(cuda, &rhs, SPEC, Dest::overwrite(&mut destination))
        .is_err());
    assert_eq!(destination.dense_data().unwrap(), before.as_slice());
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_cuda_engine_is_refused_on_host_permutations_and_value_operations() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let host = fixture(engine, 1.0);
    let mut destination = fixture(engine, 3.0);
    let before = destination.dense_data().unwrap().to_vec();
    // A nonidentity U(1) permutation is a pure Host payload replay.
    assert!(host.permute(cuda, &[1], &[0]).is_err());
    // An identity permute and an empty twist return a clone, refused alike.
    assert!(host.permute(cuda, &[0], &[1]).is_err());
    assert!(host.twist(cuda, &[], Direction::Forward).is_err());
    assert!(host.scale(cuda, 2.0).is_err());
    assert!(host.norm(cuda).is_err());
    assert!(host
        .axpby_into(cuda, Dest::accumulate(&mut destination))
        .is_err());
    assert_eq!(destination.dense_data().unwrap(), before.as_slice());
}

const MEMBERS: usize = 2;

fn stack_values(engine: &mut dyn Engine, stack: &StackedTensorMap<U1FusionRule, f64>) -> Vec<f64> {
    (0..MEMBERS)
        .flat_map(|member| {
            stack
                .member(engine, member)
                .unwrap()
                .dense_data()
                .unwrap()
                .to_vec()
        })
        .collect()
}

fn assert_close(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (got, want) in got.iter().zip(want) {
        assert!(
            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "{what}: {got} != {want}"
        );
    }
}

/// Two engines on one device each run a stacked contraction of their own
/// operands from their own scratch; operands or a destination of the other
/// engine are refused before any device work.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_stacked_contraction_runs_on_the_engine_of_its_operands() {
    let engine = &mut CpuEngine::serial();
    let first = &mut crate::common::cuda_engine();
    let second = &mut crate::common::cuda_engine();
    let (v, w) = u1_legs();
    let lhs = StackedTensorMap::pack(&members::<_, f64>(&[&v, &v], &[&w], MEMBERS, 1)).unwrap();
    let rhs = StackedTensorMap::pack(&members::<_, f64>(&[&w], &[&v], MEMBERS, 2)).unwrap();
    // An output permutation, so the core destination is scratch.
    let spec = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let output = lhs.contract(engine, &rhs, spec).unwrap();
    let expected = stack_values(engine, &output);
    let (lhs_a, rhs_a) = (lhs.place(first).unwrap(), rhs.place(first).unwrap());
    let (lhs_b, rhs_b) = (lhs.place(second).unwrap(), rhs.place(second).unwrap());
    for what in ["cold", "warm"] {
        for (cuda, lhs, rhs) in [
            (&mut *first, &lhs_a, &rhs_a),
            (&mut *second, &lhs_b, &rhs_b),
        ] {
            let output = lhs
                .contract(cuda, rhs, spec)
                .unwrap()
                .place(engine)
                .unwrap();
            assert_close(what, &stack_values(engine, &output), &expected);
        }
    }

    let mut destination_a = output.place(first).unwrap();
    let stats = cuda_transfer_stats();
    let refusals = [
        lhs_a.contract(second, &rhs_a, spec).map(drop),
        lhs_b.contract(second, &rhs_a, spec).map(drop),
        lhs_b.contract_into(second, &rhs_b, spec, Dest::overwrite(&mut destination_a)),
    ];
    for refusal in refusals {
        assert!(
            matches!(refusal, Err(symtn::Error::PlacementMismatch)),
            "{refusal:?}"
        );
    }
    assert!(
        lhs_a.contract(engine, &rhs_a, spec).is_err(),
        "a CPU engine"
    );
    assert_eq!(cuda_transfer_stats(), stats, "refused before device work");
    let destination = destination_a.place(engine).unwrap();
    assert_eq!(stack_values(engine, &destination), expected);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn placing_a_device_tensor_on_its_owning_engine_moves_and_allocates_nothing() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let host = fixture(engine, 1.0);
    let device = host.place(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    let before = cuda_transfer_stats();
    let stayed = device.place(cuda).unwrap();
    let stayed_lazy = lazy.place(cuda).unwrap();
    // No allocation, copy or transfer: the result can only share the payload.
    assert_eq!(cuda_transfer_stats(), before);
    assert_eq!(bits(&stayed), bits(&device));
    drop((stayed_lazy, lazy));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_device_stack_stays_by_one_device_copy_and_another_engine_is_refused_first() {
    let engine = &mut CpuEngine::serial();
    let first = &mut crate::common::cuda_engine();
    let second = &mut crate::common::cuda_engine();
    let (v, w) = u1_legs();
    let host = StackedTensorMap::pack(&members::<_, f64>(&[&v, &v], &[&w], MEMBERS, 3)).unwrap();
    let device = host.place(first).unwrap();

    let before = cuda_transfer_stats();
    let stayed = device.place(first).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(after.h2d_calls, before.h2d_calls, "no upload");
    assert_eq!(after.d2h_calls, before.d2h_calls, "no download");
    assert_eq!(after.copy_calls - before.copy_calls, 1, "one device copy");
    let stayed = stayed.place(engine).unwrap();
    assert_eq!(stack_values(engine, &stayed), stack_values(engine, &host));

    let before = cuda_transfer_stats();
    assert!(matches!(
        device.place(second),
        Err(symtn::Error::PlacementMismatch)
    ));
    assert_eq!(cuda_transfer_stats(), before, "refused before any copy");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_device_tensor_downloads_after_its_engine_is_dropped() {
    let engine = &mut CpuEngine::serial();
    let host = fixture(engine, 1.0);
    let (device, stack) = {
        let mut cuda = crate::common::cuda_engine();
        let (v, w) = u1_legs();
        let stack = StackedTensorMap::pack(&members::<_, f64>(&[&v], &[&w], MEMBERS, 4)).unwrap();
        (
            host.place(&mut cuda).unwrap(),
            (stack.place(&mut cuda).unwrap(), stack),
        )
    };
    let bytes = std::mem::size_of_val(host.dense_data().unwrap()) as u64;
    let before = cuda_transfer_stats();
    let back = device.place(engine).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(after.d2h_calls - before.d2h_calls, 1);
    assert_eq!(after.d2h_bytes - before.d2h_bytes, bytes);
    assert_eq!(after.h2d_calls, before.h2d_calls);
    assert_eq!(back.dense_data().unwrap(), host.dense_data().unwrap());

    let (device_stack, host_stack) = stack;
    let before = cuda_transfer_stats();
    let back = device_stack.place(engine).unwrap();
    assert_eq!(cuda_transfer_stats().d2h_calls - before.d2h_calls, 1);
    assert_eq!(
        stack_values(engine, &back),
        stack_values(engine, &host_stack)
    );
}
