//! Host vector operations on a team engine: the element maps are bitwise
//! the same at every width, and the chunked reductions compute the same
//! weighted sums, deterministically for one width.
//!
//! The forked engine is a four-worker pool with zero dispatch cost, whose
//! cost rule forks every fixture below (`engine_admission_roots` checks that
//! these operations then run on one forking root). The reference is the
//! serial engine, which runs the unchanged calling-thread loops.

use num_complex::{Complex32, Complex64};
use symtn::{CpuEngine, Dest, GradedSpace, Side, Tensor};
use symtn_operations::host_pool::eager_test_engine;

use crate::legs::{fz2_leg, su2_dim, su2_leg, u1_leg};

const THREADS: usize = 4;

fn forked() -> CpuEngine {
    eager_test_engine(THREADS)
}

fn u1() -> GradedSpace<symtn::sector::U1> {
    u1_leg(&[(-1, 5), (0, 6), (1, 4)])
}

fn su2() -> GradedSpace<crate::su2::Su2Rule> {
    su2_leg(&[(0, 3), (1, 4), (2, 2)])
}

/// Values that exercise every arm's strong zero and sign handling.
const SPECIAL: [f64; 8] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    0.0,
    -0.0,
    1.5,
    -2.25,
    3e-310,
];

/// `count`-th payload value of a fixture: `SPECIAL` entries at fixed
/// positions among ordinary ones.
fn special(count: usize, seed: usize) -> (f64, f64) {
    let k = count * 7 + seed * 3;
    if k.is_multiple_of(5) {
        (SPECIAL[k % 8], SPECIAL[(k / 5) % 8])
    } else {
        (0.25 * (k % 11) as f64 - 1.0, 0.125 * (k % 7) as f64)
    }
}

/// Small integers, so every weighted sum of products below is exact in
/// `f64` whatever its bracketing.
fn integer(count: usize, seed: usize) -> (f64, f64) {
    let k = count * 7 + seed * 5;
    ((k % 13) as f64 - 6.0, (k % 5) as f64 - 2.0)
}

fn bits<D: Copy>(data: &[D], wide: impl Fn(D) -> Complex64) -> Vec<u64> {
    data.iter()
        .flat_map(|&value| {
            let value = wide(value);
            [value.re.to_bits(), value.im.to_bits()]
        })
        .collect()
}

macro_rules! vector_matrix {
    ($module:ident, $rule:ty, $d:ty, $eps:expr, $leg:expr, $dim:expr, $scalar:expr, $wide:expr) => {
        mod $module {
            use super::*;

            type D = $d;

            type Rule = $rule;

            fn scalar(pair: (f64, f64)) -> D {
                ($scalar)(pair.0, pair.1)
            }

            fn wide(value: D) -> Complex64 {
                ($wide)(value)
            }

            fn bits(data: &[D]) -> Vec<u64> {
                super::bits(data, wide)
            }

            /// `dim(c)` of the fixture rule's sector `c`.
            fn dim(sector: &<Rule as symtn::sector::TypedSectorAdmission>::Sector) -> f64 {
                ($dim)(sector)
            }

            /// `[v, v] <- [v]`, each element `value(count)` in fill order.
            fn filled(
                engine: &mut CpuEngine,
                value: impl Fn(usize) -> (f64, f64),
            ) -> Tensor<Rule, D> {
                let v = $leg;
                let mut count = 0;
                Tensor::from_subblock_fn(engine, [&v, &v], [&v], |_, _| {
                    count += 1;
                    scalar(value(count))
                })
                .unwrap()
            }

            #[test]
            fn vector_maps_are_bitwise_independent_of_width() {
                let serial = &mut CpuEngine::serial();
                let team = &mut forked();
                let x = filled(serial, |k| special(k, 1));
                let (one, zero) = (scalar((1.0, 0.0)), scalar((0.0, 0.0)));
                let alpha = scalar((1.25, -0.5));
                let beta = scalar((-0.75, 0.25));
                for (alpha, beta) in [
                    (zero, zero),
                    (zero, beta),
                    (alpha, zero),
                    (alpha, one),
                    (alpha, beta),
                ] {
                    let run = |engine: &mut CpuEngine| {
                        let mut y = filled(engine, |k| special(k, 2));
                        x.axpby_into(engine, Dest::scaled(&mut y, alpha, beta))
                            .unwrap();
                        bits(y.dense_data().unwrap())
                    };
                    assert_eq!(run(team), run(serial), "axpby_into({alpha:?}, {beta:?})");
                }
                for factor in [zero, beta] {
                    let run = |engine: &mut CpuEngine| {
                        let mut y = filled(engine, |k| special(k, 3));
                        y.scale_in_place(engine, factor).unwrap();
                        let owned = x.scale(engine, factor).unwrap();
                        (
                            bits(y.dense_data().unwrap()),
                            bits(owned.dense_data().unwrap()),
                        )
                    };
                    assert_eq!(run(team), run(serial), "scale({factor:?})");
                }
                let y = filled(serial, |k| special(k, 4));
                let owned = |engine: &mut CpuEngine| {
                    bits(
                        x.axpby(engine, alpha, &y, beta)
                            .unwrap()
                            .dense_data()
                            .unwrap(),
                    )
                };
                assert_eq!(owned(team), owned(serial), "owned axpby");

                // A NaN destination under beta = 0 is discarded, and a NaN
                // source under alpha = 0 is not read: the strong zero holds
                // on the forked path too.
                let mut poisoned = filled(team, |_| (f64::NAN, f64::NAN));
                let finite = filled(team, |_| (2.0, 0.0));
                finite
                    .axpby_into(team, Dest::scaled(&mut poisoned, one, zero))
                    .unwrap();
                assert_eq!(
                    bits(poisoned.dense_data().unwrap()),
                    bits(finite.dense_data().unwrap())
                );
                let nan = filled(team, |_| (f64::NAN, f64::NAN));
                let mut target = filled(team, |_| (2.0, 0.0));
                nan.axpby_into(team, Dest::scaled(&mut target, zero, one))
                    .unwrap();
                assert!(target
                    .dense_data()
                    .unwrap()
                    .iter()
                    .all(|&value| wide(value).re == 2.0));
            }

            #[test]
            fn diagonal_source_axpby_into_is_bitwise_independent_of_width() {
                let v = $leg;
                let spectrum = |engine: &mut CpuEngine| {
                    let sectors = v.sectors().unwrap().to_vec();
                    let spectrum: Vec<_> = sectors
                        .iter()
                        .zip(v.degeneracies())
                        .map(|(sector, &degeneracy)| {
                            (
                                sector.clone(),
                                (0..degeneracy)
                                    .map(|i| scalar(special(i, 5)))
                                    .collect::<Vec<D>>(),
                            )
                        })
                        .collect();
                    Tensor::<_, D>::diagonal(engine, &v, spectrum).unwrap()
                };
                let beta = scalar((-0.75, 0.25));
                let run = |engine: &mut CpuEngine| {
                    let source = spectrum(engine);
                    let mut count = 0;
                    let mut y = Tensor::from_subblock_fn(engine, [&v], [&v], |_, _| {
                        count += 1;
                        scalar(special(count, 6))
                    })
                    .unwrap();
                    source
                        .axpby_into(engine, Dest::scaled(&mut y, scalar((0.5, 0.0)), beta))
                        .unwrap();
                    bits(y.dense_data().unwrap())
                };
                assert_eq!(run(&mut forked()), run(&mut CpuEngine::serial()));
            }

            /// `(x, y, Σ dim(c) conj(x) y, Σ dim(c) |x|²)`, the sums taken in the
            /// fill callbacks, over integer payloads.
            fn integer_pair(
                engine: &mut CpuEngine,
            ) -> (Tensor<Rule, D>, Tensor<Rule, D>, Complex64, f64) {
                let v = $leg;
                let (mut inner, mut norm2) = (Complex64::new(0.0, 0.0), 0.0);
                let mut count = 0;
                let x = Tensor::from_subblock_fn(engine, [&v, &v], [&v], |trees, _| {
                    count += 1;
                    let a = wide(scalar(integer(count, 1)));
                    let b = wide(scalar(integer(count, 2)));
                    let weight = dim(trees.coupled());
                    inner += a.conj() * b * weight;
                    norm2 += a.norm_sqr() * weight;
                    scalar(integer(count, 1))
                })
                .unwrap();
                let mut count = 0;
                let y = Tensor::from_subblock_fn(engine, [&v, &v], [&v], |_, _| {
                    count += 1;
                    scalar(integer(count, 2))
                })
                .unwrap();
                (x, y, inner, norm2)
            }

            #[test]
            fn forked_reductions_match_hand_values_across_chunk_cuts() {
                for engine in [&mut forked(), &mut CpuEngine::serial()] {
                    let (x, y, inner, norm2) = integer_pair(engine);
                    let value = wide(x.inner(engine, &y).unwrap());
                    let expected = wide(scalar((inner.re, inner.im)));
                    assert_eq!(value, expected);
                    // Integer entries: every partial sum is exact in the real
                    // dtype, so the norm is the correctly rounded root.
                    let rounded = wide(scalar((norm2.sqrt(), 0.0))).re;
                    assert_eq!(x.norm(engine).map(Into::<f64>::into).unwrap(), rounded);
                    let max = x
                        .dense_data()
                        .unwrap()
                        .iter()
                        .map(|&v| wide(v).norm())
                        .fold(0.0, f64::max);
                    assert_eq!(
                        x.norm_with(engine, f64::INFINITY)
                            .map(Into::<f64>::into)
                            .unwrap(),
                        wide(scalar((max, 0.0))).re
                    );
                }
            }

            #[test]
            fn forked_reductions_are_deterministic_and_within_tolerance() {
                let v = $leg;
                let mut state = 0x2513_u64;
                let mut draw = || {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (
                        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5,
                        (state >> 13) as f64 / (1u64 << 51) as f64 - 0.5,
                    )
                };
                let (mut magnitude, mut count) = (0.0, 0usize);
                let mut values = Vec::new();
                let x = Tensor::from_subblock_fn(
                    &mut CpuEngine::serial(),
                    [&v, &v],
                    [&v],
                    |trees, _| {
                        let (a, b) = (scalar(draw()), scalar(draw()));
                        values.push(b);
                        let (wa, wb) = (wide(a), wide(b));
                        magnitude += dim(trees.coupled()) * wa.norm() * wb.norm();
                        count += 1;
                        a
                    },
                )
                .unwrap();
                let mut next = values.into_iter();
                let y =
                    Tensor::from_subblock_fn(&mut CpuEngine::serial(), [&v, &v], [&v], |_, _| {
                        next.next().unwrap()
                    })
                    .unwrap();
                let team = &mut forked();
                let first = wide(x.inner(team, &y).unwrap());
                let again = wide(x.inner(team, &y).unwrap());
                let other = wide(x.inner(&mut forked(), &y).unwrap());
                assert_eq!(
                    (first.re.to_bits(), first.im.to_bits()),
                    (again.re.to_bits(), again.im.to_bits())
                );
                assert_eq!(
                    (first.re.to_bits(), first.im.to_bits()),
                    (other.re.to_bits(), other.im.to_bits())
                );
                let norm = x.norm(team).unwrap();
                assert_eq!(norm.to_bits(), x.norm(&mut forked()).unwrap().to_bits());

                // γ_N with N bounded by the element count plus the combine
                // chain, in the unit roundoff of the payload's real dtype, which
                // every sum accumulates in.
                let u = f64::max($eps, f64::EPSILON) / 2.0;
                let n = (count + 8 + THREADS) as f64;
                let gamma = 2.0 * n * u / (1.0 - 2.0 * n * u);
                let serial = wide(x.inner(&mut CpuEngine::serial(), &y).unwrap());
                let tolerance = gamma * magnitude;
                assert!((first - serial).norm() <= tolerance, "{first} vs {serial}");

                // An entrywise p-norm off the inner product: the same chunked
                // weighted sum over |x|^3, positive terms each within a few
                // ulps of `powf`, then one cube root.
                let cubic = x.norm_with(team, 3.0).unwrap();
                assert_eq!(cubic.to_bits(), x.norm_with(team, 3.0).unwrap().to_bits());
                assert_eq!(
                    cubic.to_bits(),
                    x.norm_with(&mut forked(), 3.0).unwrap().to_bits()
                );
                // `γ_N` and the `powf` ulps.
                let cubic: f64 = cubic.into();
                let serial_cubic: f64 = x.norm_with(&mut CpuEngine::serial(), 3.0).unwrap().into();
                assert!(
                    (cubic - serial_cubic).abs() <= (gamma + 16.0 * u) * serial_cubic,
                    "{cubic} vs {serial_cubic}"
                );
            }

            #[test]
            fn constructors_on_a_team_engine_store_the_serial_values() {
                // Purpose: the payload a constructor first touches on the
                // team holds bit for bit what the serial engine stores.
                let (team, serial) = (&mut forked(), &mut CpuEngine::serial());
                let v = $leg;
                let built = |engine: &mut CpuEngine| -> Vec<Tensor<Rule, D>> {
                    let mut count = 0;
                    let filled = Tensor::from_subblock_fn(engine, [&v, &v], [&v], |_, _| {
                        count += 1;
                        scalar(special(count, 3))
                    })
                    .unwrap();
                    let zeros_like = filled.zeros_like(engine).unwrap();
                    vec![
                        filled,
                        zeros_like,
                        Tensor::zeros(engine, [&v, &v], [&v]).unwrap(),
                        Tensor::rand_with_seed(engine, [&v, &v], [&v], 7).unwrap(),
                        Tensor::isomorphism(engine, [&v], [&v]).unwrap(),
                        Tensor::isometry(engine, [&v, &v], [&v]).unwrap(),
                    ]
                };
                for (forked, reference) in built(team).iter().zip(built(serial)) {
                    assert_eq!(
                        bits(forked.dense_data().unwrap()),
                        bits(reference.dense_data().unwrap())
                    );
                }
            }

            #[test]
            fn forked_norm_rescales_and_propagates_non_finite_values() {
                let team = &mut forked();
                let v = $leg;
                for magnitude in [1e200, 1e-200] {
                    let mut weight = 0.0;
                    let x = Tensor::from_subblock_fn(team, [&v, &v], [&v], |trees, _| {
                        weight += dim(trees.coupled());
                        scalar((magnitude, 0.0))
                    })
                    .unwrap();
                    let stored = wide(x.dense_data().unwrap()[0]);
                    if stored.re != magnitude {
                        continue; // not representable in this payload dtype
                    }
                    assert_eq!(
                        x.norm(team).map(Into::<f64>::into).unwrap(),
                        magnitude * weight.sqrt()
                    );
                }
                let poisoned = |value: f64| {
                    let mut count = 0;
                    Tensor::from_subblock_fn(&mut forked(), [&v, &v], [&v], |_, _| {
                        count += 1;
                        scalar(if count == 17 {
                            (value, 0.0)
                        } else {
                            (1.0, 0.0)
                        })
                    })
                    .unwrap()
                };
                let nan = poisoned(f64::NAN);
                assert!(nan.norm(team).map(Into::<f64>::into).unwrap().is_nan());
                assert!(nan
                    .norm_with(team, f64::INFINITY)
                    .map(Into::<f64>::into)
                    .unwrap()
                    .is_nan());
                let inf = poisoned(f64::INFINITY);
                assert_eq!(
                    inf.norm(team).map(Into::<f64>::into).unwrap(),
                    f64::INFINITY
                );
                assert_eq!(
                    inf.norm_with(team, f64::INFINITY)
                        .map(Into::<f64>::into)
                        .unwrap(),
                    f64::INFINITY
                );
            }
        }
    };
}

vector_matrix!(
    u1_f64,
    symtn::sector::U1,
    f64,
    0.0,
    u1(),
    |_| 1.0,
    |re: f64, _: f64| re,
    |v: f64| Complex64::new(v, 0.0)
);
vector_matrix!(
    u1_c64,
    symtn::sector::U1,
    Complex64,
    0.0,
    u1(),
    |_| 1.0,
    Complex64::new,
    |v: Complex64| v
);
vector_matrix!(
    u1_f32,
    symtn::sector::U1,
    f32,
    f32::EPSILON as f64,
    u1(),
    |_| 1.0,
    |re: f64, _: f64| re as f32,
    |v: f32| Complex64::new(v as f64, 0.0)
);
vector_matrix!(
    su2_f64,
    crate::su2::Su2Rule,
    f64,
    0.0,
    su2(),
    su2_dim,
    |re: f64, _: f64| re,
    |v: f64| Complex64::new(v, 0.0)
);
vector_matrix!(
    su2_c64,
    crate::su2::Su2Rule,
    Complex64,
    0.0,
    su2(),
    su2_dim,
    Complex64::new,
    |v: Complex64| v
);
vector_matrix!(
    su2_c32,
    crate::su2::Su2Rule,
    Complex32,
    f32::EPSILON as f64,
    su2(),
    su2_dim,
    |re: f64, im: f64| Complex32::new(re as f32, im as f32),
    |v: Complex32| Complex64::new(v.re as f64, v.im as f64)
);

/// Both sides of `cat` on a `$d` payload over the legs `$v` and `$w`, with
/// dense, lazy-adjoint and compact-diagonal operands, at several widths.
macro_rules! cat_matrix {
    ($name:ident, $d:ty, $v:expr, $w:expr, $wide:expr) => {
        #[test]
        fn $name() {
            let (v, w) = ($v, $w);
            let run = |engine: &mut CpuEngine| -> Vec<Vec<u64>> {
                let setup = &mut CpuEngine::serial();
                macro_rules! dense {
                    ($codomain:expr, $domain:expr, $seed:expr) => {
                        Tensor::<_, $d>::rand_with_seed(setup, $codomain, $domain, $seed).unwrap()
                    };
                }
                let wide = [dense!([&v, &w], [&v], 1), dense!([&v, &w], [&w], 2)];
                let tall = [dense!([&v], [&v, &w], 3), dense!([&w], [&v, &w], 4)];
                let square = dense!([&v], [&v], 5);
                let adjoint = wide.each_ref().map(|t| t.adjoint(setup).unwrap());
                let s = square.svd_compact(setup, &[0], &[1]).unwrap().s;
                let mut out = Vec::new();
                for (lhs, rhs, side) in [
                    (&wide[0], &wide[1], Side::Domain),
                    (&tall[0], &tall[1], Side::Codomain),
                    (&adjoint[0], &adjoint[1], Side::Codomain),
                ] {
                    let cat = lhs.cat(engine, rhs, side).unwrap();
                    out.push(bits(cat.dense_data().unwrap(), $wide));
                }
                for side in [Side::Domain, Side::Codomain] {
                    let cat = s.cat(engine, &s, side).unwrap();
                    out.push(bits(cat.dense_data().unwrap(), |v| Complex64::new(v, 0.0)));
                }
                out
            };
            let serial = run(&mut CpuEngine::serial());
            for threads in [2, 3, 7, 96] {
                assert_eq!(run(&mut eager_test_engine(threads)), serial, "{threads}");
            }
        }
    };
}

cat_matrix!(
    u1_cat_is_bitwise_independent_of_width,
    f64,
    u1(),
    u1_leg(&[(-1, 2), (0, 9), (2, 3)]),
    |v: f64| Complex64::new(v, 0.0)
);
cat_matrix!(
    su2_cat_is_bitwise_independent_of_width,
    Complex64,
    su2(),
    su2_leg(&[(0, 2), (2, 5)]),
    |v| v
);
cat_matrix!(
    fermionic_cat_is_bitwise_independent_of_width,
    Complex64,
    fz2_leg(&[(false, 3), (true, 4)]),
    fz2_leg(&[(true, 7)]),
    |v| v
);
