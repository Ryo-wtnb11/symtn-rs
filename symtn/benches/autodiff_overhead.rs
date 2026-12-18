//! Per-call cost of a tracked `scale` against the untracked one on a serial
//! CPU engine: `cargo bench -p symtn --features autodiff --bench
//! autodiff_overhead`. Setup is untimed; each row is warmed, then timed as
//! the mean of repeated single calls. Rows: `untracked` (`scale` on Host
//! storage), `constant` (tracked storage, nothing to record), `variable`
//! (recorded for AD), `grad` (`scale`, `inner` and the reverse pass), and
//! the nested derivatives of the same loss: `jvp(grad)` (a Hessian-vector
//! product), `grad(grad)` (the gradient of `inner(v, grad)`) and
//! `jvp(jvp)` (`jvp_scalar` twice). Each nested row records the loss and
//! both derivative calls; the JVP path has no prepared-program cache, so it
//! compiles its derivative program on every call.
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{AdRuntime, CpuEngine, Error, GradedSpace, Runtime, TensorMap};

fn time(label: &str, len: usize, mut call: impl FnMut()) {
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(50) {
        call();
    }
    let start = Instant::now();
    let mut calls = 0u64;
    while start.elapsed() < Duration::from_millis(500) {
        call();
        calls += 1;
    }
    let ns = start.elapsed().as_nanos() as f64 / calls as f64;
    println!("{label},len={len},{ns:.0} ns");
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let ad = AdRuntime::new()?;
    for (name, degeneracy) in [("small", 2), ("medium", 24)] {
        let leg = GradedSpace::try_new(
            Arc::new(U1FusionRule),
            (-2..=2).map(|charge| (U1Irrep::new(charge).unwrap(), degeneracy)),
        )?;
        let x: TensorMap<_, f64> =
            TensorMap::rand_with_seed(engine, &runtime, [&leg, &leg], [&leg], 1)?;
        let len = x.dense_data()?.len();
        time(&format!("{name},untracked"), len, || {
            black_box(x.scale(engine, 1.5).unwrap());
        });
        ad.session(engine, |s| {
            let constant = s.constant(&x)?;
            let variable = s.variable(&x)?;
            time(&format!("{name},constant"), len, || {
                black_box(constant.scale(s, 1.5).unwrap());
            });
            time(&format!("{name},variable"), len, || {
                black_box(variable.scale(s, 1.5).unwrap());
            });
            time(&format!("{name},grad"), len, || {
                let y = variable.scale(s, 1.5).unwrap();
                let loss = y.inner(s, &y).unwrap();
                black_box(s.grad(&loss, &variable).unwrap());
            });
            time(&format!("{name},jvp(grad)"), len, || {
                let y = variable.scale(s, 1.5).unwrap();
                let loss = y.inner(s, &y).unwrap();
                let g = s.grad(&loss, &variable).unwrap();
                black_box(s.jvp(&g, &variable, &x).unwrap());
            });
            time(&format!("{name},grad(grad)"), len, || {
                let y = variable.scale(s, 1.5).unwrap();
                let loss = y.inner(s, &y).unwrap();
                let g = s.grad(&loss, &variable).unwrap();
                let projected = constant.inner(s, &g).unwrap();
                black_box(s.grad(&projected, &variable).unwrap());
            });
            time(&format!("{name},jvp(jvp)"), len, || {
                let y = variable.scale(s, 1.5).unwrap();
                let loss = y.inner(s, &y).unwrap();
                let first = s.jvp_scalar(&loss, &variable, &x).unwrap();
                black_box(s.jvp_scalar(&first, &variable, &x).unwrap());
            });
            Ok::<_, Error>(())
        })?;
    }
    Ok(())
}
