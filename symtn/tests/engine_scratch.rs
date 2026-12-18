//! Eager Host contraction scratch kept in the caller's CPU engine
//! (`symtn::scratch`): a cold call allocates its route scratch, a warm call
//! allocates none of it, the kept ledger is bounded and trim releases it,
//! and stale scratch never reaches an output.
//!
//! Sizes are the public payload sizes of the operands (`op`) and the output
//! (`out`), all distinct in each fixture, so an allocation of one of them is
//! that buffer or a scratch of its size, never another fixture's.

use crate::su2::{su2_irrep, su2_rule, Su2Rule};
use std::num::NonZeroUsize;
use std::sync::Arc;
use symtn::typed::Dest;

use crate::tables::*;
use num_complex::Complex64;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{ContractSpec, CpuEngine, GradedSpace, Runtime, TensorMap};
use tenferro_runtime::ExecutionEngine;

#[cfg(feature = "cgc-gen")]
use crate::common::su_irrep;
use crate::counting_alloc;

/// Allocations of exactly each of `sizes` bytes, summed over the sizes; `f`
/// runs once per size, on `engine`, or on a fresh engine each time for
/// `None`.
fn sized_allocs(
    sizes: &[usize],
    mut engine: Option<&mut CpuEngine>,
    mut f: impl FnMut(&mut CpuEngine),
) -> u64 {
    sizes
        .iter()
        .map(|&bytes| {
            let mut fresh = CpuEngine::serial();
            let engine = match engine.as_deref_mut() {
                Some(engine) => engine,
                None => &mut fresh,
            };
            counting_alloc::measure_matching(bytes..=bytes, || f(engine))
                .1
                .matched_calls
        })
        .sum()
}

fn payload_bytes<R, D>(t: &TensorMap<R, D>) -> usize {
    std::mem::size_of_val(t.dense_data().unwrap())
}

fn u1(base: usize) -> GradedSpace<U1FusionRule> {
    GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(-1, base), (0, base + 1), (1, base)]
            .map(|(charge, n)| (U1Irrep::new(charge).unwrap(), n)),
    )
    .unwrap()
}

fn su2(base: usize) -> GradedSpace<Su2Rule> {
    GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(0, base), (1, base + 1), (2, 1)].map(|(twice, n)| (su2_irrep(twice), n)),
    )
    .unwrap()
}

/// The two contraction shapes of every matrix row.
///
/// - `3x3`: `a: [c, q] ← [p]`, `b: [r] ← [c, s]`, contracting `a`'s codomain
///   `c` with `b`'s domain `c`: both operands are transformed into core form.
/// - `4x2`: `a: [p, q] ← [c, r]`, `b: [c] ← [s]`, contracting `c`, with the
///   output `(p, s | q, r)` mixing the operands' legs: the core writes a
///   destination that one output transform moves into the result.
macro_rules! cases {
    ($engine:expr, $runtime:expr, $leg:ident, $d:ty) => {{
        let (c, p, q, r, s) = ($leg(2), $leg(3), $leg(4), $leg(5), $leg(6));
        let three = (
            "3x3",
            TensorMap::<_, $d>::rand_with_seed($engine, $runtime, [&c, &q], [&p], 1).unwrap(),
            TensorMap::<_, $d>::rand_with_seed($engine, $runtime, [&r], [&c, &s], 2).unwrap(),
            ContractSpec {
                lhs: &[0],
                rhs: &[1],
                codomain: &[0, 1],
                domain: &[2, 3],
            },
        );
        let four = (
            "4x2",
            TensorMap::<_, $d>::rand_with_seed($engine, $runtime, [&p, &q], [&c, &r], 3).unwrap(),
            TensorMap::<_, $d>::rand_with_seed($engine, $runtime, [&c], [&s], 4).unwrap(),
            ContractSpec {
                lhs: &[2],
                rhs: &[0],
                codomain: &[0, 3],
                domain: &[1, 2],
            },
        );
        [three, four]
    }};
}

/// Runs `$body` with `(name, a, b, spec, op, out)` for every row of the
/// matrix {U(1), SU(2)} × {f64, c64} × {3x3, 4x2}.
macro_rules! for_each_case {
    (|$name:ident, $a:ident, $b:ident, $spec:ident, $op:ident, $out:ident, $one:ident, $zero:ident| $body:block) => {{
        let setup = &mut CpuEngine::serial();
        let runtime = Runtime::new();
        for_each_case!(@rule setup, &runtime, u1, f64, $name, $a, $b, $spec, $op, $out, $one, $zero, $body);
        for_each_case!(@rule setup, &runtime, u1, Complex64, $name, $a, $b, $spec, $op, $out, $one, $zero, $body);
        for_each_case!(@rule setup, &runtime, su2, f64, $name, $a, $b, $spec, $op, $out, $one, $zero, $body);
        for_each_case!(@rule setup, &runtime, su2, Complex64, $name, $a, $b, $spec, $op, $out, $one, $zero, $body);
    }};
    (@rule $setup:expr, $runtime:expr, $leg:ident, $d:ty, $name:ident, $a:ident, $b:ident, $spec:ident, $op:ident, $out:ident, $one:ident, $zero:ident, $body:block) => {
        for (shape, $a, $b, $spec) in cases!($setup, $runtime, $leg, $d) {
            let $name = format!("{} {} {shape}", stringify!($leg), stringify!($d));
            let reference = $a.contract($setup, &$b, &$spec).unwrap();
            let $op = [payload_bytes(&$a), payload_bytes(&$b)];
            let $out = payload_bytes(&reference);
            assert!($op[0] != $op[1] && !$op.contains(&$out), "{}: sizes coincide", $name);
            let $one = <$d>::from(1.0);
            let $zero = <$d>::from(0.0);
            $body
        }
    };
}

#[test]
fn cold_plain_contract_into_allocates_route_scratch() {
    let _serial = counting_alloc::serial();
    for_each_case!(|name, a, b, spec, op, out, one, zero| {
        let mut dst = a.contract(&mut CpuEngine::serial(), &b, &spec).unwrap();
        let mut into = |engine: &mut CpuEngine| {
            a.contract_into(engine, &b, &spec, Dest::scaled(&mut dst, one, zero))
                .unwrap()
        };
        // What: a fresh engine keeps nothing, so the transformed operand (and,
        // for the output transform, the core destination) is allocated; the
        // destination is preallocated, so none of these is the output.
        assert!(sized_allocs(&op, None, &mut into) >= 1, "{name}: op");
        if name.ends_with("4x2") {
            assert!(sized_allocs(&[out], None, &mut into) >= 1, "{name}: out");
        }
    });
}

#[test]
fn warm_plain_contract_allocates_no_operand_or_core_scratch() {
    let _serial = counting_alloc::serial();
    for_each_case!(|name, a, b, spec, op, out, one, zero| {
        let engine = &mut CpuEngine::serial();
        let mut dst = a.contract(engine, &b, &spec).unwrap();
        let sizes = [op[0], op[1], out];
        let mut owned = |engine: &mut CpuEngine| drop(a.contract(engine, &b, &spec).unwrap());
        // What: cold, an owned call allocates more than its one output.
        assert!(sized_allocs(&sizes, None, &mut owned) >= 2, "{name}: cold");
        a.contract_into(engine, &b, &spec, Dest::scaled(&mut dst, one, zero))
            .unwrap();
        // What: warm, an owned call allocates its output alone, and a
        // destination call nothing of these sizes.
        assert_eq!(
            sized_allocs(&sizes, Some(engine), &mut owned),
            1,
            "{name}: owned"
        );
        let into = |engine: &mut CpuEngine| {
            a.contract_into(engine, &b, &spec, Dest::scaled(&mut dst, one, zero))
                .unwrap()
        };
        assert_eq!(sized_allocs(&sizes, Some(engine), into), 0, "{name}: into");
    });
}

/// Planar contraction: U(1), which delegates to the ordinary contraction,
/// and Fibonacci, whose planar dispatch transposes both operands.
#[test]
fn warm_planar_contract_allocates_no_route_scratch() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let setup = &mut CpuEngine::serial();
    let spec = ContractSpec {
        lhs: &[0, 2],
        rhs: &[2, 0],
        codomain: &[0, 1],
        domain: &[3, 2],
    };
    macro_rules! check {
        ($name:expr, $v:expr, $w:expr, $d:ty) => {{
            let (v, w) = ($v, $w);
            let a =
                TensorMap::<_, $d>::rand_with_seed(setup, &runtime, [&v, &w], [&v, &w], 1).unwrap();
            let b =
                TensorMap::<_, $d>::rand_with_seed(setup, &runtime, [&v, &w], [&v, &w], 2).unwrap();
            let sizes = [payload_bytes(&a)];
            let out = a.planar_contract(setup, &b, &spec).unwrap();
            assert_ne!(payload_bytes(&out), sizes[0], "{}: sizes coincide", $name);
            let mut call =
                |engine: &mut CpuEngine| drop(a.planar_contract(engine, &b, &spec).unwrap());
            assert!(
                sized_allocs(&sizes, None, &mut call) >= 1,
                "{}: cold",
                $name
            );
            let engine = &mut CpuEngine::serial();
            call(engine);
            assert_eq!(
                sized_allocs(&sizes, Some(engine), &mut call),
                0,
                "{}: warm",
                $name
            );
        }};
    }
    check!("U(1)", u1(3), u1(4), f64);
    let fib = |a, b| {
        GradedSpace::try_new(
            Arc::new(table_fibonacci()),
            [(fib_object(1), a), (fib_object(2), b)],
        )
        .unwrap()
    };
    check!("Fibonacci", fib(3, 4), fib(5, 2), Complex64);
}

/// The checked Generic route, over SU(3) with fusion multiplicity.
#[cfg(feature = "cgc-gen")]
#[test]
fn warm_checked_generic_contract_allocates_no_route_scratch() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let setup = &mut CpuEngine::serial();
    let leg = |n| {
        GradedSpace::try_new(
            Arc::new(
                symtn::sector::LieGroupFusionRule::<symtn::sector::CheckedGenericAdmissionMode>::new(
                    fusion_symbols::lie::GroupId::su(3).unwrap(),
                )
                .unwrap(),
            ),
            [(su_irrep(&[1i64, 1]), n)],
        )
        .unwrap()
    };
    let (c, p, q, r, s) = (leg(3), leg(5), leg(7), leg(4), leg(6));
    let a = TensorMap::<_, f64>::rand_with_seed(setup, &runtime, [&c, &q], [&p], 1).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(setup, &runtime, [&r], [&c, &s], 2).unwrap();
    let spec = ContractSpec {
        lhs: &[0],
        rhs: &[1],
        codomain: &[0, 1],
        domain: &[2, 3],
    };
    let out = a.contract(setup, &b, &spec).unwrap();
    let sizes = [payload_bytes(&a), payload_bytes(&b)];
    assert!(sizes[0] != sizes[1] && !sizes.contains(&payload_bytes(&out)));
    let mut call = |engine: &mut CpuEngine| drop(a.contract(engine, &b, &spec).unwrap());
    assert!(sized_allocs(&sizes, None, &mut call) >= 1, "cold");
    let engine = &mut CpuEngine::serial();
    call(engine);
    assert_eq!(sized_allocs(&sizes, Some(engine), &mut call), 0, "warm");
}

#[test]
fn refused_contract_into_keeps_the_engine_scratch() {
    let _serial = counting_alloc::serial();
    // What: a contraction refused for its destination leaves the engine's
    // kept scratch as it was, so the next call is as warm as the last one.
    for_each_case!(|name, a, b, spec, op, out, one, zero| {
        let engine = &mut CpuEngine::serial();
        let mut dst = a.contract(engine, &b, &spec).unwrap();
        let into = |engine: &mut CpuEngine, dst: &mut _| {
            a.contract_into(engine, &b, &spec, Dest::scaled(dst, one, zero))
        };
        into(engine, &mut dst).unwrap();
        let kept = symtn::scratch::retained_bytes(engine);
        // Not the result's space: an operand's own.
        let mut other = a.materialize(engine).unwrap();
        assert!(into(engine, &mut other).is_err(), "{name}: refused");
        assert_eq!(symtn::scratch::retained_bytes(engine), kept, "{name}");
        let warm = sized_allocs(&[op[0], op[1], out], Some(engine), |engine| {
            into(engine, &mut dst).unwrap()
        });
        assert_eq!(warm, 0, "{name}: warm after the refusal");
    });
    // The checked Generic route, over SU(3) with fusion multiplicity.
    #[cfg(feature = "cgc-gen")]
    {
        let runtime = Runtime::new();
        let engine = &mut CpuEngine::serial();
        let leg = |n| {
            GradedSpace::try_new(
                Arc::new(
                    symtn::sector::LieGroupFusionRule::<
                        symtn::sector::CheckedGenericAdmissionMode,
                    >::new(fusion_symbols::lie::GroupId::su(3).unwrap())
                    .unwrap(),
                ),
                [(su_irrep(&[1i64, 1]), n)],
            )
            .unwrap()
        };
        let (c, p, q, r, s) = (leg(3), leg(5), leg(7), leg(4), leg(6));
        let a = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&c, &q], [&p], 1).unwrap();
        let b = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&r], [&c, &s], 2).unwrap();
        let spec = ContractSpec {
            lhs: &[0],
            rhs: &[1],
            codomain: &[0, 1],
            domain: &[2, 3],
        };
        let mut dst = a.contract(engine, &b, &spec).unwrap();
        a.contract_into(engine, &b, &spec, Dest::overwrite(&mut dst))
            .unwrap();
        let kept = symtn::scratch::retained_bytes(engine);
        let mut other = a.materialize(engine).unwrap();
        assert!(a
            .contract_into(engine, &b, &spec, Dest::overwrite(&mut other))
            .is_err());
        assert_eq!(symtn::scratch::retained_bytes(engine), kept, "checked");
    }
}

/// Caller-thread bytes one warm `call` allocates on `engine`, after two
/// warm-up calls.
fn warm_bytes(engine: &mut CpuEngine, mut call: impl FnMut(&mut CpuEngine)) -> u64 {
    call(engine);
    call(engine);
    counting_alloc::measure(|| call(engine)).1.bytes
}

/// One warm owned `permute` on `engine`: its caller-thread allocations of
/// exactly the result's payload size, and the bytes of all the others.
macro_rules! warm_owned_permute {
    ($engine:expr, $x:expr, $out:expr) => {{
        let out = $out;
        let all = warm_bytes($engine, |e| drop($x.permute(e, &[0, 3], &[2, 1]).unwrap()));
        let (_, payload) = counting_alloc::measure_matching(out..=out, || {
            $x.permute($engine, &[0, 3], &[2, 1]).unwrap()
        });
        (payload.matched_calls, all - out as u64)
    }};
}

#[test]
fn warm_tree_transform_allocates_no_scratch() {
    let _serial = counting_alloc::serial();
    // What: a tree transform takes its staging and replay scratch from the
    // engine it ran on before, at every engine width. Scratch (a pack buffer,
    // a converted coefficient) grows with the degeneracies, so each row
    // compares a small and a large fixture of the same sectors:
    // - a repeated `_into` onto a proved destination allocates nothing;
    // - a repeated `_into` that stages anew (a lazy adjoint source is never
    //   a proved one) allocates the same bytes for both fixtures;
    // - a repeated owned transform allocates its one payload plus the same
    //   bytes for both fixtures.
    let setup = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    macro_rules! row {
        ($leg:ident, $d:ty, $width:expr) => {{
            let name = format!("{} {} width {}", stringify!($leg), stringify!($d), $width);
            let mut engine = match $width {
                1 => CpuEngine::serial(),
                width => symtn_operations::host_pool::eager_test_engine(width),
            };
            let engine = &mut engine;
            let tensor = |setup: &mut CpuEngine, base: usize| {
                let (v, p) = ($leg(base), $leg(1));
                TensorMap::<_, $d>::rand_with_seed(setup, &runtime, [&v, &p], [&p, &v], 7).unwrap()
            };
            let (small, large) = (tensor(setup, 2), tensor(setup, 5));
            if $width > 1 {
                symtn_operations::settle_movement_calibration(engine, |e| {
                    large.permute(e, &[0, 3], &[2, 1]).unwrap();
                });
            }
            let (mut owned, mut staged) = (Vec::new(), Vec::new());
            for x in [&small, &large] {
                let mut dst = x.permute(engine, &[0, 3], &[2, 1]).unwrap();
                let proved = warm_bytes(engine, |e| {
                    x.permute_into(e, &[0, 3], &[2, 1], Dest::overwrite(&mut dst))
                        .unwrap()
                });
                assert_eq!(proved, 0, "{name}: into");
                let (payloads, other) = warm_owned_permute!(engine, x, payload_bytes(&dst));
                assert_eq!(payloads, 1, "{name}: owned payload");
                owned.push(other);
                let adjoint = x.adjoint(engine).unwrap();
                let permuted = adjoint.permute(engine, &[0, 3], &[2, 1]).unwrap();
                let mut dst = permuted.materialize(engine).unwrap();
                staged.push(warm_bytes(engine, |e| {
                    adjoint
                        .permute_into(e, &[0, 3], &[2, 1], Dest::overwrite(&mut dst))
                        .unwrap()
                }));
            }
            assert_eq!(owned[0], owned[1], "{name}: owned scratch");
            assert_eq!(staged[0], staged[1], "{name}: staged into scratch");
        }};
    }
    for width in [1, 3] {
        row!(u1, f64, width);
        row!(u1, Complex64, width);
        row!(su2, f64, width);
        row!(su2, Complex64, width);
    }
    // The compact rank-(1, 1) swap, which reads the bond spectrum through
    // the staged structure: it leaves its context in the engine, its result
    // is the spectrum, one value per degeneracy index, and nothing else
    // grows.
    let engine = &mut CpuEngine::serial();
    let swap = [2usize, 5].map(|base| {
        let sectors = [(0, base), (1, base + 1), (2, 1)];
        let values = sectors.iter().map(|&(_, n)| n).sum::<usize>() * std::mem::size_of::<f64>();
        let diagonal = TensorMap::<Su2Rule, f64>::diagonal(
            engine,
            &runtime,
            &su2(base),
            sectors.map(|(twice, n)| symtn::typed::SectorSpectrum {
                sector: su2_irrep(twice),
                values: vec![1.0; n],
            }),
        )
        .unwrap();
        warm_bytes(engine, |e| drop(diagonal.permute(e, &[1], &[0]).unwrap())) - values as u64
    });
    assert_eq!(swap[0], swap[1], "compact swap scratch");
    assert!(symtn::scratch::retained_bytes(engine) > 0, "compact swap");
    // The checked Generic route, over SU(3) with fusion multiplicity; it
    // stages every `_into`.
    #[cfg(feature = "cgc-gen")]
    {
        let leg = |n| {
            GradedSpace::try_new(
                Arc::new(
                    symtn::sector::LieGroupFusionRule::<
                        symtn::sector::CheckedGenericAdmissionMode,
                    >::new(fusion_symbols::lie::GroupId::su(3).unwrap())
                    .unwrap(),
                ),
                [(su_irrep(&[1i64, 1]), n)],
            )
            .unwrap()
        };
        let checked = [2usize, 5].map(|base| {
            let (v, p) = (leg(base), leg(1));
            let x = TensorMap::<_, f64>::rand_with_seed(setup, &runtime, [&v, &p], [&p, &v], 7)
                .unwrap();
            let mut dst = x.permute(engine, &[0, 3], &[2, 1]).unwrap();
            warm_bytes(engine, |e| {
                x.permute_into(e, &[0, 3], &[2, 1], Dest::overwrite(&mut dst))
                    .unwrap()
            })
        });
        assert_eq!(checked[0], checked[1], "checked Generic into scratch");
    }
}

#[test]
fn engine_scratch_is_bounded_across_route_switching_and_trim_releases_it() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut CpuEngine::serial();
    // An output transform (the core writes a destination) and a copyC route
    // (a default-order temporary, then one permute), on one f64 U(1) lane.
    let shapes = |engine: &mut CpuEngine, scale: usize| {
        let (c, p, q, r, s) = (
            u1(scale),
            u1(scale + 1),
            u1(scale + 2),
            u1(scale + 3),
            u1(scale + 4),
        );
        let a =
            TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&p, &q], [&c, &r], 3).unwrap();
        let b = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&c], [&s], 4).unwrap();
        let x = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&p, &q], [&c], 5).unwrap();
        let y = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&c], [&s], 6).unwrap();
        (a, b, x, y)
    };
    let dynamic_tree = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 3],
        domain: &[1, 2],
    };
    let copy_c = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[1, 0],
        domain: &[2],
    };
    let (large, small) = (shapes(engine, 4), shapes(engine, 1));
    type U1 = TensorMap<U1FusionRule, f64>;
    let run = |engine: &mut CpuEngine, (a, b, x, y): &(U1, U1, U1, U1)| {
        let first = a.contract(engine, b, &dynamic_tree).unwrap();
        let second = x.contract(engine, y, &copy_c).unwrap();
        (payload_bytes(&first), payload_bytes(&second))
    };
    let (dynamic_out, copy_c_out) = run(engine, &large);
    let after_large = symtn::scratch::retained_bytes(engine);
    // What: the larger core destination and the transformed operand are
    // kept; the two routes share one core destination.
    assert!(after_large >= dynamic_out.max(copy_c_out) + payload_bytes(&large.0));
    run(engine, &small);
    assert_eq!(
        symtn::scratch::retained_bytes(engine),
        after_large,
        "high-water mark"
    );
    // What: the second large call grows nothing.
    run(engine, &large);
    assert_eq!(symtn::scratch::retained_bytes(engine), after_large);
    // What: trim frees at least what was reported, and leaves nothing.
    let ((), trimmed) = counting_alloc::measure(|| symtn::scratch::trim(engine));
    assert!(trimmed.freed_bytes >= after_large as u64, "{trimmed:?}");
    assert_eq!(symtn::scratch::retained_bytes(engine), 0);
    // What: the next call is cold again.
    let ((), cold) = counting_alloc::measure_matching(dynamic_out..=dynamic_out, || {
        drop(large.0.contract(engine, &large.1, &dynamic_tree).unwrap())
    });
    assert!(
        cold.matched_calls >= 2,
        "output and core destination: {cold:?}"
    );
}

/// Sets the engine's extension-store byte limit through tenferro's own
/// procedure (the one `symtn::scratch` documents).
fn set_byte_limit(engine: &mut CpuEngine, bytes: usize) {
    let mut store = engine.take_extension_caches();
    store.set_limits(
        store
            .limits()
            .with_max_retained_bytes(NonZeroUsize::new(bytes).unwrap()),
    );
    engine.restore_extension_caches(store);
}

/// A byte limit below any contraction lease (its context box alone exceeds
/// it) that still fits the empty slot recording a refusal.
const REFUSING_LIMIT: usize = 4096;

/// One owned U(1) f64 contraction with an output transform, on `engine`.
fn u1_contraction(runtime: &Runtime) -> impl Fn(&mut CpuEngine) + '_ {
    let setup = &mut CpuEngine::serial();
    let (c, p, q, r, s) = (u1(2), u1(3), u1(4), u1(5), u1(6));
    let a = TensorMap::<_, f64>::rand_with_seed(setup, runtime, [&p, &q], [&c, &r], 1).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(setup, runtime, [&c], [&s], 2).unwrap();
    move |engine| {
        let spec = ContractSpec {
            lhs: &[2],
            rhs: &[0],
            codomain: &[0, 3],
            domain: &[1, 2],
        };
        drop(a.contract(engine, &b, &spec).unwrap());
    }
}

/// The counts of `stats` after `calls` more contractions.
fn counts_after(engine: &mut CpuEngine, call: &dyn Fn(&mut CpuEngine), calls: usize) -> [u64; 3] {
    for _ in 0..calls {
        call(engine);
    }
    let stats = symtn::scratch::stats(engine);
    [
        stats.cold_checkouts,
        stats.shed_checkins,
        stats.dropped_checkins,
    ]
}

/// `[cold, shed, dropped]`: a check-in the store's limits refuse is counted,
/// the first one (no slot yet) as every later one.
#[test]
fn refused_checkin_counted() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let call = u1_contraction(&runtime);
    let engine = &mut CpuEngine::serial();
    set_byte_limit(engine, REFUSING_LIMIT);
    assert_eq!(counts_after(engine, &call, 1), [0, 0, 1], "first");
    assert_eq!(counts_after(engine, &call, 1), [1, 0, 2], "second");
}

/// `[cold, shed, dropped]` over an eager sequence: a warm engine counts
/// nothing; after a refusal each call is cold until the limit admits the
/// lease again, and then warm again.
#[test]
fn cold_checkouts_counted() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let call = u1_contraction(&runtime);
    let engine = &mut CpuEngine::serial();
    assert_eq!(counts_after(engine, &call, 3), [0, 0, 0], "warm");
    set_byte_limit(engine, REFUSING_LIMIT);
    assert_eq!(counts_after(engine, &call, 2), [1, 0, 2], "refused");
    set_byte_limit(engine, 64 << 20);
    assert_eq!(counts_after(engine, &call, 1), [2, 0, 2], "admitted again");
    assert_eq!(counts_after(engine, &call, 2), [2, 0, 2], "warm again");
}

/// `trim` removes the slots and with them their counts.
#[test]
fn trim_resets_stats() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let call = u1_contraction(&runtime);
    let engine = &mut CpuEngine::serial();
    set_byte_limit(engine, REFUSING_LIMIT);
    assert_ne!(counts_after(engine, &call, 2), [0; 3]);
    symtn::scratch::trim(engine);
    assert_eq!(
        symtn::scratch::stats(engine),
        symtn::scratch::ScratchStats::default()
    );
}

/// Whole-lease dropping: with a budget that fits the f64 lane alone and the
/// c64 lane alone but not both, alternating the two keeps both cold, until
/// the limit is raised.
#[test]
fn whole_lease_dropping_keeps_mixed_lanes_cold_until_the_limit_is_raised() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut CpuEngine::serial();
    let (c, p, q, r, s) = (u1(2), u1(3), u1(4), u1(5), u1(6));
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&p, &q], [&c, &r], 1).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&c], [&s], 2).unwrap();
    let x =
        TensorMap::<_, Complex64>::rand_with_seed(engine, &runtime, [&p, &q], [&c, &r], 3).unwrap();
    let y = TensorMap::<_, Complex64>::rand_with_seed(engine, &runtime, [&c], [&s], 4).unwrap();
    let spec = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 3],
        domain: &[1, 2],
    };
    let real = |engine: &mut CpuEngine| drop(a.contract(engine, &b, &spec).unwrap());
    let complex = |engine: &mut CpuEngine| drop(x.contract(engine, &y, &spec).unwrap());
    let ledger = |engine: &mut CpuEngine, calls: &[&dyn Fn(&mut CpuEngine)]| {
        symtn::scratch::trim(engine);
        for call in calls {
            call(engine);
        }
        symtn::scratch::retained_bytes(engine)
    };
    let (real_alone, complex_alone) = (ledger(engine, &[&real]), ledger(engine, &[&complex]));
    let both = ledger(engine, &[&real, &complex]);
    let limit = real_alone.max(complex_alone);
    assert!(limit < both, "the fixture must not fit both lanes");
    // The core destinations, one per lane.
    let (real_dst, complex_dst) = (
        payload_bytes(&a.contract(engine, &b, &spec).unwrap()),
        payload_bytes(&x.contract(engine, &y, &spec).unwrap()),
    );
    let core_destination = |engine: &mut CpuEngine, bytes: usize, call: &dyn Fn(&mut CpuEngine)| {
        counting_alloc::measure_matching(bytes..=bytes, || call(engine))
            .1
            .matched_calls
    };

    symtn::scratch::trim(engine);
    set_byte_limit(engine, limit);
    for round in 0..3 {
        // What: each call allocates its output and its core destination.
        assert_eq!(
            core_destination(engine, real_dst, &real),
            2,
            "round {round}: f64"
        );
        assert_eq!(
            core_destination(engine, complex_dst, &complex),
            2,
            "round {round}: c64"
        );
    }

    set_byte_limit(engine, both * 2);
    real(engine);
    complex(engine);
    // What: both lanes fit now, so each call allocates its output alone.
    assert_eq!(core_destination(engine, real_dst, &real), 1, "warm f64");
    assert_eq!(
        core_destination(engine, complex_dst, &complex),
        1,
        "warm c64"
    );
}

type U1Map = TensorMap<U1FusionRule, f64>;

/// `contract` over the physical dense expansions: `lhs_axes` against
/// `rhs_axes`, the open legs (lhs, then rhs) arranged in `order`. Column-major
/// throughout, as `PhysicalDense`.
fn dense_contract(
    a: &symtn::typed::PhysicalDense<f64>,
    b: &symtn::typed::PhysicalDense<f64>,
    (lhs_axes, rhs_axes): (&[usize], &[usize]),
    order: &[usize],
) -> Vec<f64> {
    let open = |shape: &[usize], contracted: &[usize]| {
        (0..shape.len())
            .filter(|axis| !contracted.contains(axis))
            .collect::<Vec<_>>()
    };
    let (open_a, open_b) = (open(&a.shape, lhs_axes), open(&b.shape, rhs_axes));
    let open_dims: Vec<usize> = open_a
        .iter()
        .map(|&axis| a.shape[axis])
        .chain(open_b.iter().map(|&axis| b.shape[axis]))
        .collect();
    let out_dims: Vec<usize> = order.iter().map(|&axis| open_dims[axis]).collect();
    let sum_dims: Vec<usize> = lhs_axes.iter().map(|&axis| a.shape[axis]).collect();
    let decode = |mut linear: usize, dims: &[usize]| {
        dims.iter()
            .map(|&extent| {
                let index = linear % extent;
                linear /= extent;
                index
            })
            .collect::<Vec<_>>()
    };
    let encode = |index: &[usize], dims: &[usize]| {
        index
            .iter()
            .zip(dims)
            .rev()
            .fold(0, |linear, (&i, &extent)| linear * extent + i)
    };
    (0..out_dims.iter().product::<usize>())
        .map(|linear| {
            let out = decode(linear, &out_dims);
            let mut open_index = vec![0; open_dims.len()];
            for (position, &axis) in order.iter().enumerate() {
                open_index[axis] = out[position];
            }
            (0..sum_dims.iter().product::<usize>())
                .map(|k| {
                    let summed = decode(k, &sum_dims);
                    let mut ia = vec![0; a.shape.len()];
                    let mut ib = vec![0; b.shape.len()];
                    for (n, &axis) in open_a.iter().enumerate() {
                        ia[axis] = open_index[n];
                    }
                    for (n, &axis) in open_b.iter().enumerate() {
                        ib[axis] = open_index[open_a.len() + n];
                    }
                    for (n, (&la, &rb)) in lhs_axes.iter().zip(rhs_axes).enumerate() {
                        ia[la] = summed[n];
                        ib[rb] = summed[n];
                    }
                    a.data[encode(&ia, &a.shape)] * b.data[encode(&ib, &b.shape)]
                })
                .sum()
        })
        .collect()
}

/// Stale scratch: right before every checked call, a call of the same route
/// and then one of the other route over NaN/Inf operands of the full shapes
/// fill the engine-kept scratch (the transformed operand and the core
/// destination the DynamicTree and `copyC` routes share). The finite owned and destination calls that follow, of the
/// same shapes, of a smaller prefix, and with inactive core blocks, still
/// match the dense expansion.
#[test]
fn stale_engine_scratch_never_reaches_the_output() {
    let _serial = counting_alloc::serial();
    let runtime = Runtime::new();
    let engine = &mut CpuEngine::serial();
    let leg = |pairs: &[(i32, usize)]| {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            pairs
                .iter()
                .map(|&(charge, n)| (U1Irrep::new(charge).unwrap(), n)),
        )
        .unwrap()
    };
    let poison = |n: usize| {
        if n.is_multiple_of(2) {
            f64::NAN
        } else {
            f64::INFINITY
        }
    };
    let finite = |n: usize| 0.25 + (n % 7) as f64 * 0.125;
    let filled = |codomain: &[&GradedSpace<U1FusionRule>],
                  domain: &[&GradedSpace<U1FusionRule>],
                  value: &dyn Fn(usize) -> f64| {
        let mut n = 0;
        U1Map::from_subblock_fn(
            &mut CpuEngine::serial(),
            &runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            |_, _| {
                n += 1;
                value(n)
            },
        )
        .unwrap()
    };
    // `copyC`: `a[v, v | w] b[w | v] -> [v2, v1 | v3]`, a default-order
    // temporary, then one permute. DynamicTree: `a[v, v | w, v] b[w | v] ->
    // [v1, v4 | v2, v3]`, `a` transformed into core form, the core writing a
    // destination that one output transform moves into the result.
    let routes: [(&str, bool, ContractSpec<'static>); 2] = [
        (
            "copyC",
            false,
            ContractSpec {
                lhs: &[2],
                rhs: &[0],
                codomain: &[1, 0],
                domain: &[2],
            },
        ),
        (
            "DynamicTree",
            true,
            ContractSpec {
                lhs: &[2],
                rhs: &[0],
                codomain: &[0, 3],
                domain: &[1, 2],
            },
        ),
    ];
    let large = leg(&[(-1, 3), (0, 2), (1, 3)]);
    let small = leg(&[(-1, 1), (0, 2), (1, 1)]);
    let w = leg(&[(-1, 2), (0, 3), (1, 2)]);
    // With `w` of charge 0 only, the output blocks whose last leg has charge
    // ±1 have no contributing term, though the poisoned run wrote them.
    let neutral = leg(&[(0, 3)]);
    let operands = |wide: bool,
                    v: &GradedSpace<U1FusionRule>,
                    w: &GradedSpace<U1FusionRule>,
                    value: &dyn Fn(usize) -> f64| {
        let a = if wide {
            filled(&[v, v], &[w, v], value)
        } else {
            filled(&[v, v], &[w], value)
        };
        (a, filled(&[w], &[v], value))
    };
    let poisoned = routes.map(|(_, wide, _)| operands(wide, &large, &w, &poison));
    for (checked, &(route, wide, ref spec)) in routes.iter().enumerate() {
        // The routes share the lane's core destination, so the other route's
        // poisoned run comes last: a CopyC read follows a DynamicTree write
        // and the reverse.
        let poison_scratch = |engine: &mut CpuEngine| {
            for poisoner in [checked, 1 - checked] {
                let (a, b) = &poisoned[poisoner];
                let spec = &routes[poisoner].2;
                let mut dst = a.contract(engine, b, spec).unwrap();
                a.contract_into(engine, b, spec, Dest::overwrite(&mut dst))
                    .unwrap();
            }
        };
        let order: Vec<usize> = spec.codomain.iter().chain(spec.domain).copied().collect();
        for (case, v, w) in [
            ("same shapes", &large, &w),
            ("smaller prefix", &small, &w),
            ("inactive core blocks", &large, &neutral),
        ] {
            let what = format!("{route}, {case}");
            let (a, b) = operands(wide, v, w, &finite);
            let want = dense_contract(
                &a.to_physical_dense(&mut CpuEngine::serial()).unwrap(),
                &b.to_physical_dense(&mut CpuEngine::serial()).unwrap(),
                (spec.lhs, spec.rhs),
                &order,
            );
            let dense = |t: &U1Map| t.to_physical_dense(&mut CpuEngine::serial()).unwrap().data;
            poison_scratch(engine);
            let owned = a.contract(engine, &b, spec).unwrap();
            crate::numerics::assert_slices_close(
                &format!("{what}: owned"),
                &dense(&owned),
                &want,
                16,
            );
            // A destination of the right space that holds non-finite values.
            let (pa, pb) = operands(wide, v, w, &poison);
            let mut dst = pa.contract(&mut CpuEngine::serial(), &pb, spec).unwrap();
            poison_scratch(engine);
            a.contract_into(engine, &b, spec, Dest::overwrite(&mut dst))
                .unwrap();
            crate::numerics::assert_slices_close(&format!("{what}: into"), &dense(&dst), &want, 16);
        }
    }
}
