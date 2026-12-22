//! Threads: a `CpuEngine` over a `Pool` (with a `PinStrategy` and a
//! `CpuBatchPolicy`) gives the serial engine's result, and concurrent
//! operations each take their own engine while sharing tensors and `Runtime`.
//!
//! Run with `cargo run -p symtn --example threads`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine, GradedSpace, PinStrategy, Pool};
use symtn::typed::{Runtime, TensorMap};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rt = Runtime::new();
    let charges = (-2..=2).map(|c| (U1Irrep::new(c).unwrap(), 16));
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), charges)?;
    let serial = &mut CpuEngine::serial();
    let a = TensorMap::<_, f64>::rand_with_seed(serial, &rt, [&v, &v], [&v], 1)?;
    let b = TensorMap::<_, f64>::rand_with_seed(serial, &rt, [&v], [&v, &v], 2)?;
    let want = a.compose(serial, &b)?;

    // A pool of four threads, packed onto the lowest CPUs. The engine's batch
    // policy decides how grouped blocks share them; `Inner` gives every
    // block's GEMM the whole pool.
    let pool = Pool::builder()
        .threads(4)
        .pin_strategy(PinStrategy::Pack)
        .build()?;
    let policy = CpuBatchPolicy::new(CpuBatchStrategy::Inner);
    let pooled = &mut CpuEngine::new(pool).with_batch_policy(policy);
    let got = a.compose(pooled, &b)?;
    let err = got.axpby(pooled, 1.0, &want, -1.0)?.norm(pooled, 2.0)?;
    assert!(err <= 1e-12 * want.norm(pooled, 2.0)?);
    pooled.set_batch_policy(CpuBatchPolicy::default()); // back to `Auto`

    // One engine per thread; the tensors and the Runtime are shared.
    let norms: Vec<f64> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    let engine = &mut CpuEngine::serial();
                    a.compose(engine, &b)?.norm(engine, 2.0)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap())
            .collect::<Result<_, _>>()
    })?;
    assert_eq!(norms[0], norms[1]);

    println!(
        "|a b| = {} on 4 threads and on 2 concurrent serial engines",
        norms[0]
    );
    println!("threads: assertions passed");
    Ok(())
}
