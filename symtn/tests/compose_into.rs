//! `compose_into` is `destination = α · compose + β · destination`, TensorKit
//! `mul!(C, A, B, α, β)`, for every braiding style, both admission modes and
//! every operand representation.
//!
//! The oracle is `compose` combined with the destination's prior entries by
//! scalar arithmetic; one Fibonacci composition is calculated by hand. The
//! payload dtypes and the partial block coverage are in
//! `into_coefficient_pairs.rs`, the refusals in `destination_on_failure.rs`.

use symtn::bounds::TensorRule;
use symtn::sector::{charge, spin, FermionParity, FermionParityIrrep, Lie, U1};
use symtn::{Complex64, CpuEngine, Dest, GradedSpace, Tensor};

use crate::tables::*;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn random<R: TensorRule<Complex64>>(
    codomain: &[&GradedSpace<R>],
    domain: &[&GradedSpace<R>],
    seed: u64,
) -> Tensor<R, Complex64> {
    let engine = &mut CpuEngine::serial();
    let (codomain, domain) = (codomain.iter().copied(), domain.iter().copied());
    Tensor::rand_with_seed(engine, codomain, domain, seed).unwrap()
}

/// `a.compose_into(b)` against `α · a.compose(b) + β · before`, with a NaN
/// destination where `β = 0`.
fn check<R: TensorRule<Complex64>>(what: &str, a: &Tensor<R, Complex64>, b: &Tensor<R, Complex64>) {
    let engine = &mut CpuEngine::serial();
    let product = a.compose(engine, b).unwrap().materialize(engine).unwrap();
    let product_data = product.dense_data().unwrap();
    let (codomain, domain) = (product.codomain(), product.domain());
    for (alpha, beta) in [
        (c(1.0, 0.0), c(0.0, 0.0)),
        (c(1.0, 0.0), c(1.0, 0.0)),
        (c(0.5, -2.0), c(0.0, 0.0)),
        (c(0.5, -2.0), c(1.5, 0.75)),
        (c(0.0, 0.0), c(1.5, 0.75)),
    ] {
        let mut next = 0.0;
        let mut out =
            Tensor::<R, Complex64>::from_subblock_fn(engine, &codomain, &domain, |_, _| {
                next += 1.0;
                if beta == c(0.0, 0.0) {
                    c(f64::NAN, 0.0)
                } else {
                    c(next, -0.5 * next)
                }
            })
            .unwrap();
        let before = out.dense_data().unwrap().to_vec();
        let destination = if (alpha, beta) == (c(1.0, 0.0), c(0.0, 0.0)) {
            Dest::overwrite(&mut out)
        } else if (alpha, beta) == (c(1.0, 0.0), c(1.0, 0.0)) {
            Dest::accumulate(&mut out)
        } else {
            Dest::scaled(&mut out, alpha, beta)
        };
        a.compose_into(engine, b, destination).unwrap();
        for ((&got, &before), &product) in out
            .dense_data()
            .unwrap()
            .iter()
            .zip(&before)
            .zip(product_data)
        {
            let want = if beta == c(0.0, 0.0) {
                alpha * product
            } else {
                alpha * product + beta * before
            };
            assert!(
                (got - want).norm() <= 1e-11 * (1.0 + want.norm()),
                "{what} alpha {alpha} beta {beta}: {got} != {want}"
            );
        }
    }
}

/// Dense, lazy-adjoint and compact operands on the legs `v` and `w`; `w` is a
/// dual leg, so a fermionic rule would show a supertrace twist.
fn check_rule<R: TensorRule<Complex64>>(what: &str, v: &GradedSpace<R>, w: &GradedSpace<R>) {
    let engine = &mut CpuEngine::serial();
    let a = random(&[v, w], &[v, w], 1);
    let b = random(&[v, w], &[v], 2);
    check(&format!("{what} dense"), &a, &b);
    check(
        &format!("{what} lazy adjoints"),
        &b.adjoint(engine).unwrap(),
        &a.adjoint(engine).unwrap(),
    );
    let mut diagonal = |scale: f64| {
        let spectra = v
            .sectors()
            .unwrap()
            .into_iter()
            .zip(v.degeneracies())
            .map(|(sector, &n)| (sector, (0..n).map(|i| c(scale, i as f64)).collect()))
            .collect::<Vec<_>>();
        Tensor::<R, Complex64>::diagonal(engine, v, spectra).unwrap()
    };
    let (d, e) = (diagonal(2.0), diagonal(-3.0));
    check(&format!("{what} dense by diagonal"), &b, &d);
    check(
        &format!("{what} diagonal by dense"),
        &d,
        &random(&[v], &[v, w], 3),
    );
    check(&format!("{what} diagonal by diagonal"), &d, &e);
}

#[test]
fn bosonic_compose_into() {
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 3)]).unwrap();
    check_rule("U1", &v, &v.dual().unwrap());
    let v = GradedSpace::new(Lie::su2(), [(spin(0), 2), (spin(1) / 2, 2)]).unwrap();
    check_rule("SU2", &v, &v.dual().unwrap());
}

#[test]
fn fermionic_compose_into() {
    let (even, odd) = (FermionParityIrrep::EVEN, FermionParityIrrep::ODD);
    let v = GradedSpace::new(FermionParity, [(even, 2), (odd, 3)]).unwrap();
    check_rule("fZ2", &v, &v.dual().unwrap());
}

#[test]
fn anyonic_compose_into() {
    let v = GradedSpace::new(table_fibonacci(), [(fib_object(1), 2), (fib_object(2), 3)]).unwrap();
    check_rule("Fibonacci", &v, &v.dual().unwrap());
}

/// Checked Generic admission with outer multiplicity: `8 ⊗ 8` holds `8`
/// twice.
#[cfg(feature = "cgc-gen")]
#[test]
fn checked_generic_compose_into() {
    let v = GradedSpace::new(Lie::su(3).unwrap(), [([0, 0], 1), ([1, 1], 2)]).unwrap();
    check_rule("SU3", &v, &v.dual().unwrap());
}

/// Fibonacci `[v] ← [v, v]` after `[v, v] ← [v]` with `v = 1 ⊕ τ`, by hand.
/// Composition multiplies the matrices of each coupled sector, whose inner
/// index is the channel `(1, 1)`, `(τ, τ)` of `1` and `(1, τ)`, `(τ, 1)`,
/// `(τ, τ)` of `τ`:
///
/// - `1`: `1 · 2 + 2i · (-i) = 4`;
/// - `τ`: `3 · 1 + (-1) · 2i + (1 + i) · 4 = 7 + 2i`.
#[test]
fn fibonacci_compose_into_by_hand() {
    let engine = &mut CpuEngine::serial();
    let (one, tau) = (fib_object(1), fib_object(2));
    let v = GradedSpace::new(table_fibonacci(), [(one, 1), (tau, 1)]).unwrap();
    let entry = |coupled: &TableObject,
                 channel: &[TableObject],
                 ones: [Complex64; 2],
                 taus: [Complex64; 3]| {
        let channel = [channel[0] == tau, channel[1] == tau];
        match (*coupled == tau, channel) {
            (false, [false, false]) => ones[0],
            (false, [true, true]) => ones[1],
            (true, [false, true]) => taus[0],
            (true, [true, false]) => taus[1],
            (true, [true, true]) => taus[2],
            other => panic!("not a Fibonacci channel: {other:?}"),
        }
    };
    let a = Tensor::<_, Complex64>::from_subblock_fn(engine, [&v], [&v, &v], |trees, _| {
        entry(
            trees.coupled(),
            trees.domain_uncoupled(),
            [c(1.0, 0.0), c(0.0, 2.0)],
            [c(3.0, 0.0), c(-1.0, 0.0), c(1.0, 1.0)],
        )
    })
    .unwrap();
    let b = Tensor::<_, Complex64>::from_subblock_fn(engine, [&v, &v], [&v], |trees, _| {
        entry(
            trees.coupled(),
            trees.codomain_uncoupled(),
            [c(2.0, 0.0), c(0.0, -1.0)],
            [c(1.0, 0.0), c(0.0, 2.0), c(4.0, 0.0)],
        )
    })
    .unwrap();
    // Before: 1 on the unit, i on τ.
    let mut out = Tensor::<_, Complex64>::from_subblock_fn(engine, [&v], [&v], |trees, _| {
        if *trees.coupled() == tau {
            c(0.0, 1.0)
        } else {
            c(1.0, 0.0)
        }
    })
    .unwrap();
    let blocks = |out: &Tensor<_, Complex64>| {
        [one, tau].map(|sector| out.block(sector).unwrap().get(0, 0).unwrap())
    };
    a.compose_into(engine, &b, Dest::scaled(&mut out, c(0.0, 1.0), c(2.0, 0.0)))
        .unwrap();
    assert_eq!(blocks(&out), [c(2.0, 4.0), c(-2.0, 9.0)]);
    a.compose_into(engine, &b, Dest::accumulate(&mut out))
        .unwrap();
    assert_eq!(blocks(&out), [c(6.0, 4.0), c(5.0, 11.0)]);
    a.compose_into(engine, &b, Dest::overwrite(&mut out))
        .unwrap();
    assert_eq!(blocks(&out), [c(4.0, 0.0), c(7.0, 2.0)]);
}
