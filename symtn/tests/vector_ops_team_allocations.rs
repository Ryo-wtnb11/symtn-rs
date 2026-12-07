//! Allocation contract of the Host vector operations on a team engine: the
//! in-place maps allocate nothing at any width, and every other operation's
//! forked path allocates a fixed number of calls that does not grow with the
//! payload (one table per chunk or per coupled region at most).

use std::hint::black_box;

use num_complex::Complex64;
use symtn::typed::{CpuEngine, Dest, Runtime, TensorMap};
use symtn_operations::host_pool::{eager_test_engine, region, HostPoolSite};

use crate::counting_alloc;
use crate::legs::{su2_leg, u1_leg};

/// Allocating calls of `operation` on the calling thread and on the members
/// of `engine`'s team, the threads that run its sections (none of these
/// operations lends the whole pool to a library through `Exec::external`).
///
/// Why not every thread of the process: the pool's worker outside the team
/// and other tests' threads allocate on their own schedule (a worker's first
/// sleep boxes its lock on Apple targets), which no warm-up can order before
/// the window.
fn calls<T>(engine: &mut CpuEngine, operation: impl FnOnce(&mut CpuEngine) -> T) -> u64 {
    let members = |engine: &mut CpuEngine, set: fn()| {
        region(engine, HostPoolSite::Replay, |exec| {
            exec.broadcast(|_| set())
        })
        .unwrap()
        .unwrap()
    };
    members(engine, counting_alloc::join);
    let (value, calls) = counting_alloc::measure_joined(|| operation(engine));
    black_box(value);
    members(engine, counting_alloc::leave);
    calls
}

/// Calls of each operation on a `[v, v] <- [v]` pair of dtype `$d`, each
/// warmed once first.
macro_rules! op_calls {
    ($engine:expr, $runtime:expr, $v:expr, $d:ty, $scale:expr) => {{
        let setup = &mut CpuEngine::serial();
        let x: TensorMap<_, $d> =
            TensorMap::rand_with_seed(setup, $runtime, [$v, $v], [$v], 61).unwrap();
        let mut y: TensorMap<_, $d> =
            TensorMap::rand_with_seed(setup, $runtime, [$v, $v], [$v], 62).unwrap();
        let (one, zero, scale) = (<$d>::from(1.0), <$d>::from(0.0), $scale);
        let engine: &mut CpuEngine = $engine;
        let mut rows = Vec::new();
        let mut row = |what: &'static str, op: &mut dyn FnMut(&mut CpuEngine)| {
            op(engine);
            rows.push((what, calls(engine, |e| op(e))));
        };
        row("axpby_into", &mut |e| {
            x.axpby_into(e, Dest::scaled(&mut y, scale, one)).unwrap()
        });
        row("copy", &mut |e| {
            x.axpby_into(e, Dest::scaled(&mut y, one, zero)).unwrap()
        });
        row("scale_in_place", &mut |e| {
            y.scale_in_place(e, scale).unwrap()
        });
        row("scale", &mut |e| drop(x.scale(e, scale).unwrap()));
        row("axpby", &mut |e| drop(x.axpby(e, scale, &x, one).unwrap()));
        row("inner", &mut |e| {
            black_box(x.inner(e, &x).unwrap());
        });
        row("norm", &mut |e| {
            black_box(x.norm(e, 2.0).unwrap());
        });
        rows
    }};
}

fn check(small: Vec<(&'static str, u64)>, large: Vec<(&'static str, u64)>) {
    for ((what, small), (_, large)) in small.into_iter().zip(large) {
        if matches!(what, "axpby_into" | "copy" | "scale_in_place") {
            assert_eq!(
                (small, large),
                (0, 0),
                "{what}: an in-place map allocates nothing"
            );
        } else {
            counting_alloc::assert_same_calls(what, small, large);
        }
    }
}

#[test]
fn vector_ops_allocate_independently_of_the_payload() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut eager_test_engine(4);

    // Unique fusion: the same sectors, every degeneracy scaled.
    let (small, large) = (
        u1_leg(&[(-1, 5), (0, 6), (1, 4)]),
        u1_leg(&[(-1, 20), (0, 24), (1, 16)]),
    );
    check(
        op_calls!(engine, &runtime, &small, f64, 0.5),
        op_calls!(engine, &runtime, &large, f64, 0.5),
    );

    // Weighted (non-Unique): the same coupled regions, larger degeneracies.
    let (small, large) = (
        su2_leg(&[(0, 3), (1, 4), (2, 2)]),
        su2_leg(&[(0, 9), (1, 12), (2, 6)]),
    );
    let scale = Complex64::new(0.5, -0.25);
    check(
        op_calls!(engine, &runtime, &small, Complex64, scale),
        op_calls!(engine, &runtime, &large, Complex64, scale),
    );
}
