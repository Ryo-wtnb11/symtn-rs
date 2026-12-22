//! CUDA placement: open a `CudaEngine`, `place` Host tensors on device 0,
//! `compose` and `svd_trunc` there, `place` the results back and compare
//! them with the Host computation. Needs a CUDA device to run.
//!
//! Run with `cargo run -p symtn --features cuda --example cuda`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::Truncation;
use symtn::typed::{CpuEngine, CudaDeviceId, CudaEngine, GradedSpace, Runtime, Svd, TensorMap};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cpu = &mut CpuEngine::serial();
    // Opening compiles the device kernels: hold one engine per device.
    let cuda = &mut CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 8), (q(1), 4)])?;
    let a = TensorMap::<_, f64>::rand_with_seed(cpu, &rt, [&v, &v], [&v], 1)?;
    let b = TensorMap::<_, f64>::rand_with_seed(cpu, &rt, [&v], [&v], 2)?;

    // A round trip changes no value.
    let device_a = a.place(cuda)?;
    assert_eq!(device_a.place(cpu)?.dense_data()?, a.dense_data()?);

    // Each operation runs on the engine that holds its operands.
    let device_b = b.place(cuda)?;
    let device_ab = device_a.compose(cuda, &device_b)?;
    let host_ab = a.compose(cpu, &b)?;
    let ab = device_ab.place(cpu)?;
    let scale = host_ab.norm(cpu, 2.0)?;
    assert!(ab.axpby(cpu, 1.0, &host_ab, -1.0)?.norm(cpu, 2.0)? < 1e-12 * scale);

    let rank = Truncation::rank(6);
    let (Svd { u, s, vh }, device_cut) = device_ab.svd_trunc(cuda, &[0, 1], &[2], &rank)?;
    let (_, host_cut) = host_ab.svd_trunc(cpu, &[0, 1], &[2], &rank)?;
    assert!((device_cut.error - host_cut.error).abs() < 1e-10 * scale);
    let approx = u.compose(cuda, &s)?.compose(cuda, &vh)?.place(cpu)?;
    let residual = approx.axpby(cpu, 1.0, &host_ab, -1.0)?.norm(cpu, 2.0)?;
    assert!((residual - host_cut.error).abs() < 1e-10 * scale);

    println!(
        "rank-6 truncation error {} on device and Host",
        device_cut.error
    );
    println!("cuda: assertions passed");
    Ok(())
}
