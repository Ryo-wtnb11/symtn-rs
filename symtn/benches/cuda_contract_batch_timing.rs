//! Timing harness for stacked `contract` on CUDA (Core, SwappedCore,
//! signed Core and DynamicTree routes) against the eager per-member loop.
//! Run on a free GPU with `cargo bench -p symtn --no-default-features
//! --features cuda,cpu-faer --bench cuda_contract_batch_timing`.
//!
//! Timings are evidence, never a CI threshold. Host elapsed times bracket host
//! submission without an explicit device synchronization, so they are not GPU
//! completion times. Host allocation counts cover the calling thread and CUDA
//! counters cover symtn's submission boundary, not provider-internal kernels
//! or allocations.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::Dest;
use symtn_core as sector_types;
#[path = "../tests/common/mod.rs"]
mod common;
#[path = "../../tests/support"]
mod support {
    use num_complex::{Complex32, Complex64};
    pub mod numerics;
}
use support::numerics;
#[macro_use]
#[allow(unused_macros)]
#[path = "../tests/contract_cases/mod.rs"]
mod contract_cases;
#[path = "../../tests/support/counting_alloc.rs"]
mod counting_alloc;

use common::DeviceRule;
use contract_cases::{
    candidate_core_probes, fermion_u1, fermionic_twist_roles, fill, su2, u1_inactive_cases,
    u1_reordered, Case, FermionU1,
};
use std::hint::black_box;
use std::time::{Duration, Instant};
use symtn::expert::{cuda_transfer_stats, CudaTransferStats};
use symtn::{CpuEngine, CudaDeviceId, CudaEngine, Engine, StackedTensorMap, TensorMap};

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

#[derive(Clone, Copy)]
struct Observation {
    elapsed: Duration,
    host_calls: usize,
    host_bytes: usize,
    cuda: CudaTransferStats,
}

impl std::fmt::Display for Observation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "host_elapsed={:?}/{} alloc/{} bytes/{:?}",
            self.elapsed, self.host_calls, self.host_bytes, self.cuda
        )
    }
}

fn observe<T>(run: impl FnOnce() -> T) -> (T, Observation) {
    let ((value, elapsed, before, after), host) = counting_alloc::measure(|| {
        let before = cuda_transfer_stats();
        let start = Instant::now();
        let value = run();
        let elapsed = start.elapsed();
        (value, elapsed, before, cuda_transfer_stats())
    });
    let (host_calls, host_bytes) = (host.calls as usize, host.bytes as usize);
    let cuda = CudaTransferStats {
        h2d_calls: after.h2d_calls - before.h2d_calls,
        h2d_bytes: after.h2d_bytes - before.h2d_bytes,
        d2h_calls: after.d2h_calls - before.d2h_calls,
        d2h_bytes: after.d2h_bytes - before.d2h_bytes,
        device_allocs: after.device_allocs - before.device_allocs,
        gemm_calls: after.gemm_calls - before.gemm_calls,
        solver_calls: after.solver_calls - before.solver_calls,
        copy_calls: after.copy_calls - before.copy_calls,
        elementwise_calls: after.elementwise_calls - before.elementwise_calls,
        gauge_ops: after.gauge_ops - before.gauge_ops,
        move_launches: after.move_launches - before.move_launches,
        grouped_gemm_launches: after.grouped_gemm_launches - before.grouped_gemm_launches,
        small_factor_launches: after.small_factor_launches - before.small_factor_launches,
    };
    (
        value,
        Observation {
            elapsed,
            host_calls,
            host_bytes,
            cuda,
        },
    )
}

fn median(mut samples: Vec<Observation>) -> Observation {
    samples.sort_by_key(|sample| sample.elapsed);
    samples[samples.len() / 2]
}

fn run<R: DeviceRule>(cpu: &mut dyn Engine, cuda: &mut CudaEngine, case: &Case<R, f64>) {
    let median_of = |run: &mut dyn FnMut()| median((0..11).map(|_| observe(&mut *run).1).collect());
    for count in [1, 2, 17] {
        let left: Vec<_> = (0..count)
            .map(|i| case.lhs.scale(&mut *cpu, 1.0 + i as f64 / 8.0).unwrap())
            .collect();
        let right: Vec<_> = (0..count)
            .map(|i| case.rhs.scale(&mut *cpu, 1.0 - i as f64 / 32.0).unwrap())
            .collect();
        let lhs = StackedTensorMap::pack(&left).unwrap().place(cuda).unwrap();
        let rhs = StackedTensorMap::pack(&right).unwrap().place(cuda).unwrap();
        // The cold call plans the route and uploads its device state.
        symtn::cache::clear();
        symtn::scratch::trim(cuda);
        let (_, cold) = observe(|| {
            black_box(lhs.contract(cuda, &rhs, case.spec()).unwrap());
        });
        let warm = median_of(&mut || {
            black_box(lhs.contract(cuda, &rhs, case.spec()).unwrap());
        });
        let dest = case.host(&mut *cpu);
        let mut dst = StackedTensorMap::pack(&vec![&dest; count])
            .unwrap()
            .place(cuda)
            .unwrap();
        let warm_into = median_of(&mut || {
            lhs.contract_into(cuda, &rhs, case.spec(), Dest::overwrite(&mut dst))
                .unwrap();
        });
        let retained = symtn::scratch::engine_stats(cuda).retained_bytes;
        let eager_inputs: Vec<_> = left
            .iter()
            .zip(&right)
            .map(|(a, b)| (a.place(cuda).unwrap(), b.place(cuda).unwrap()))
            .collect();
        let eager = median_of(&mut || {
            for (a, b) in &eager_inputs {
                black_box(a.contract(cuda, b, case.spec()).unwrap());
            }
        });
        eprintln!(
            "{} B={count} f64: cold={cold}; warm={warm}; warm_into={warm_into}; eager_members={eager}; engine_retained_bytes={retained}",
            case.name
        );
    }
}

fn main() {
    let cpu = &mut CpuEngine::serial();
    let cuda = &mut CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let [_, inactive, _] = u1_inactive_cases::<f64>(cpu);
    run(cpu, cuda, &inactive);
    let reordered = u1_reordered::<f64>(cpu);
    run(cpu, cuda, &reordered);
    for case in fermionic_twist_roles::<FermionU1, f64>(
        cpu,
        &fermion_u1(),
        [
            "fZ2xU1 A copied",
            "fZ2xU1 canonical",
            "fZ2xU1 B copied",
            "fZ2xU1 both",
        ],
        71,
    ) {
        run(cpu, cuda, &case);
    }
    for (case, _) in candidate_core_probes::<_, f64>(cpu, &su2()) {
        if matches!(case.name, "C1" | "C2") {
            run(cpu, cuda, &case);
        }
    }
    let space = fermion_u1();
    let dual = space.dual().unwrap();
    let a = TensorMap::<_, f64>::from_subblock_fn(cpu, [&space], [&dual], fill(201)).unwrap();
    let b = TensorMap::<_, f64>::from_subblock_fn(cpu, [&dual], [&space], fill(202)).unwrap();
    for swapped in [false, true] {
        let (lhs, rhs) = if swapped { (&b, &a) } else { (&a, &b) };
        let case = Case {
            name: ["signed direct", "signed swapped"][usize::from(swapped)],
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            lhs_axes: vec![usize::from(!swapped)],
            rhs_axes: vec![usize::from(swapped)],
            output_axes: if swapped { vec![1, 0] } else { vec![0, 1] },
            dense: false,
        };
        run(cpu, cuda, &case);
    }
}
