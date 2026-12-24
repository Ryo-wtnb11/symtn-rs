//! `StackedTensorMap::compose` on CUDA against TensorKit's `mul!` per block.
//!
//! CUDA transfer counters are thread-local, so these tests run concurrently.
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration stacked_compose_cuda:: -- --ignored`.

#![cfg(feature = "cuda")]

use std::fmt::Debug;

use num_complex::Complex64;
use symtn::{CpuEngine, CudaEngine, Engine, GradedSpace, StackedTensorMap};

use crate::common::{DevicePayload, DeviceRule};
use crate::fixtures::counted_with;
use crate::numerics;
use crate::prepared::{compose_oracle, fz2u1_legs, members, su2_legs, u1_legs};

fn check<R, D>(
    engine: &mut dyn Engine,
    cuda: &mut CudaEngine,
    label: &str,
    (v, w): (GradedSpace<R>, GradedSpace<R>),
) where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Debug,
    D: DevicePayload,
{
    for count in [1, 2, 17] {
        let label = format!("{label} {} B={count}", D::NAME);
        let a = members::<R, D>(&[&v, &v], &[&w], count, 1);
        let b = members::<R, D>(&[&w], &[&v], count, 2);
        let lhs = StackedTensorMap::pack(&a).unwrap().place(cuda).unwrap();
        let rhs = StackedTensorMap::pack(&b).unwrap().place(cuda).unwrap();
        lhs.compose(cuda, &rhs).unwrap();
        let (output, warm) = counted_with(|| lhs.compose(cuda, &rhs).unwrap());
        assert_eq!(
            (warm.h2d_calls, warm.d2h_calls, warm.device_allocs),
            (0, 0, 1),
            "{label}: a warm call allocates its output alone"
        );
        assert_eq!(
            (warm.grouped_gemm_launches, warm.gemm_calls, warm.copy_calls),
            (1, 0, 0),
            "{label}: the core's jobs share one grouped launch"
        );
        let output = output.place(&mut CpuEngine::serial()).unwrap();
        // An upper bound on the inner dimension of a block.
        let terms = a[0].dense_data().unwrap().len();
        for (index, (x, y)) in a.iter().zip(&b).enumerate() {
            let eager = x.compose(engine, y).unwrap();
            let (oracle, unreached) = compose_oracle(x, y, &eager);
            assert!(unreached > 0, "{label}: fixture must have inactive blocks");
            numerics::assert_nonzero_slices_close(
                &format!("{label}: member {index}"),
                output.member(engine, index).unwrap().dense_data().unwrap(),
                &oracle,
                terms,
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn compose_equals_the_oracle_in_one_launch() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    check::<_, f64>(engine, cuda, "U1", u1_legs());
    check::<_, Complex64>(engine, cuda, "U1", u1_legs());
    check::<_, f64>(engine, cuda, "SU2", su2_legs());
    check::<_, Complex64>(engine, cuda, "SU2", su2_legs());
    check::<_, f64>(engine, cuda, "fZ2xU1", fz2u1_legs());
    check::<_, Complex64>(engine, cuda, "fZ2xU1", fz2u1_legs());
}
