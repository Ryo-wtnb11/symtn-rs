//! `trace_pairs` over complex categorical scalars.
//!
//! No shipped rule has non-real symbols and symmetric braiding (AnyonWiki's
//! symmetric tables are real), so the values are checked on the downstream
//! category [`Alternating`]: `R(a, b) = ω^{a₁b₂ − a₂b₁} (−1)^{p_a p_b}`, trivial F.
//!
//! Oracle: TensorKit `_trace_permute!`'s coefficient, by hand. With every F,
//! `dim` and Frobenius–Schur phase one, permuting `x` (the first leg) past `w`
//! next to its partner gives `R(x, w)`, and the twist of a non-dual `x` gives
//! `θ_x`; so, with `x` over the sectors of the first leg `X`,
//!
//! `tr(t)[w m; w n] = Σ_x R(x, w) θ_x^{[X not dual]} Σ_i t[x i, w m, …, w n, …]`
//!
//! for both `t: X ⊗ W ← W ⊗ X` and `t: X ⊗ W ⊗ X* ← W`. On the adjoint the
//! legs lie in reversed order, so `x` passes `w` the other way:
//! `R(w, x) = conj R(x, w)`, times the conjugated element.
//!
//! Not TensorKit's `UniqueFusion` value: the fast path of `braid(::FusionTree)`
//! (0.17.5, `fusiontrees/braiding_manipulations.jl:228`) multiplies `R(b, a)`
//! when `a` passes `b`, while `artin_braid`, which every other fusion style
//! uses, multiplies `R(a, b)`. They agree only for `R(a, b) = R(b, a)`, as in
//! every sector TensorKit ships. Both fusion styles follow `artin_braid` here.

use crate::alternating_category::{alternating, braid_phase, sign, AlternatingRule, Charge};
use crate::table_fixture::{assert_close, fnv1a, unit_interval};
use crate::tables::{table_fibonacci, table_ising, table_object};
use num_complex::Complex64;
use symtn::bounds::TensorRule;
use symtn::error::{BraidingOp, OperationError};
use symtn::{Dest, Error, GradedSpace, TensorMap};

type Tensor = TensorMap<AlternatingRule, Complex64>;

fn hashed(x: Charge, w: Charge, index: [usize; 4]) -> Complex64 {
    let key = format!("{x:?}{w:?}{index:?}");
    Complex64::new(
        unit_interval(fnv1a(&key)),
        unit_interval(fnv1a(&(key + "i"))),
    )
}

/// Both sources on `X = V` and `X = V*`, under both fusion styles, traced
/// with the pair in both orders, owned and into a destination.
fn check(adjoint: bool) {
    let engine = &mut symtn::CpuEngine::serial();
    let (x_sectors, w_sectors) = (
        [
            (Charge(1, 0, 1), 2),
            (Charge(1, 2, 0), 1),
            (Charge(0, 2, 1), 2),
        ],
        [(Charge(0, 1, 1), 2), (Charge(2, 1, 0), 3)],
    );
    let (alpha, beta) = (Complex64::new(0.5, -1.5), Complex64::new(-0.25, 2.0));
    for simple in [false, true] {
        let rule = alternating(simple);
        let v = GradedSpace::new(rule.clone(), x_sectors).unwrap();
        let w = GradedSpace::new(rule, w_sectors).unwrap();
        for x_leg in [v.clone(), v.dual().unwrap()] {
            let closing = x_leg.dual().unwrap();
            for bent in [false, true] {
                // `index` of `hashed` is `[i, m, n, i']`.
                let t: Tensor = if bent {
                    TensorMap::from_subblock_fn(engine, [&x_leg, &w, &closing], [&w], |t, k| {
                        let u = t.codomain_uncoupled();
                        hashed(u[0], u[1], [k[0], k[1], k[3], k[2]])
                    })
                } else {
                    TensorMap::from_subblock_fn(engine, [&x_leg, &w], [&w, &x_leg], |t, k| {
                        let u = t.codomain_uncoupled();
                        // Blocks off the traced diagonal must not contribute.
                        if t.domain_uncoupled() == [u[1], u[0]] {
                            hashed(u[0], u[1], [k[0], k[1], k[2], k[3]])
                        } else {
                            Complex64::new(1.0e3, 1.0e3)
                        }
                    })
                }
                .unwrap();
                let source = if adjoint {
                    t.adjoint(engine).unwrap()
                } else {
                    t
                };
                let pair = match (adjoint, bent) {
                    (false, false) => (0, 3),
                    (false, true) => (0, 2),
                    (true, false) => (1, 2),
                    (true, true) => (1, 3),
                };
                let expected = |charge: Charge, row: usize, column: usize| -> Complex64 {
                    let (m, n) = if adjoint {
                        (column, row)
                    } else {
                        (row, column)
                    };
                    let value: Complex64 = x_sectors
                        .iter()
                        .flat_map(|&(label, d)| (0..d).map(move |i| (label, i)))
                        .map(|(label, i)| {
                            let x = if x_leg.is_dual() {
                                Charge((3 - label.0) % 3, (3 - label.1) % 3, label.2)
                            } else {
                                label
                            };
                            let twist = if x_leg.is_dual() { 1.0 } else { sign(x.2) };
                            braid_phase(x, charge) * twist * hashed(x, charge, [i, m, n, i])
                        })
                        .sum();
                    if adjoint {
                        value.conj()
                    } else {
                        value
                    }
                };
                for pair in [pair, (pair.1, pair.0)] {
                    let what = format!(
                        "simple {simple}, dual {}, bent {bent}, {pair:?}",
                        x_leg.is_dual()
                    );
                    let owned = source.trace_pairs(engine, &[pair]).unwrap();
                    let fill = Complex64::new(3.0, 1.0);
                    let mut into: Tensor =
                        TensorMap::from_subblock_fn(engine, [&w], [&w], |_, _| fill).unwrap();
                    source
                        .trace_pairs_into(engine, &[pair], Dest::scaled(&mut into, alpha, beta))
                        .unwrap();
                    assert_eq!(owned.subblock_count(), w_sectors.len());
                    for ((trees, block), (_, written)) in
                        owned.subblocks().unwrap().zip(into.subblocks().unwrap())
                    {
                        for m in 0..block.shape()[0] {
                            for n in 0..block.shape()[1] {
                                let want = expected(*trees.coupled(), m, n);
                                assert_close(&what, *block.get(&[m, n]).unwrap(), want);
                                assert_close(
                                    &what,
                                    *written.get(&[m, n]).unwrap(),
                                    alpha * want + beta * fill,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn trace_weighs_by_complex_braid() {
    check(false);
}

/// The lazy adjoint is read through its parent's payload: the element is
/// conjugated, the coefficient is the adjoint's own.
#[test]
fn lazy_adjoint_trace_weighs_by_its_own_braid() {
    check(true);
}

/// TensorKit `trace_permute!`: `SectorMismatch` unless the braiding is
/// symmetric.
#[test]
fn anyonic_trace_refused() {
    fn refused<R: TensorRule<Complex64>>(v: &GradedSpace<R>) {
        let engine = &mut symtn::CpuEngine::serial();
        let t: TensorMap<R, Complex64> =
            TensorMap::rand_with_seed(engine, [v, v], [v, v], 7).unwrap();
        for source in [t.adjoint(engine).unwrap(), t] {
            let error = source.trace_pairs(engine, &[(0, 2)]).err().unwrap();
            assert!(
                matches!(&error, Error::Operation(operation) if matches!(
                    **operation,
                    OperationError::UnsupportedContractionBraiding {
                        operation: BraidingOp::Trace,
                        ..
                    }
                )),
                "{error:?}"
            );
        }
    }
    let (fibonacci, ising) = (table_fibonacci(), table_ising());
    let (tau, sigma) = (table_object(&fibonacci, 2), table_object(&ising, 3));
    refused(&GradedSpace::new(fibonacci, [(tau, 2)]).unwrap());
    refused(&GradedSpace::new(ising, [(sigma, 2)]).unwrap());
}
