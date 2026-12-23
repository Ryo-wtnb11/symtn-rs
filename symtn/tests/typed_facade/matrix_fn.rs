//! `map_diagonal` cells only multiplicity-free categories express: a
//! non-self-dual U(1) bond and SU(2)'s physical expansion. The contracts both
//! admission modes share are in `admission_modes/matrix_fn.rs`.

use super::*;
use crate::su2::{su2_irrep, su2_rule};

fn bits_f64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn map_diagonal_matches_hand_built_diagonals_on_a_dual_u1_bond() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // What: the result is the compact diagonal whose values are `f` of the
    // stored values, sector by sector, on the receiver's own (dual) bond.
    // Oracle: diagonals built from hand-computed literals.
    let runtime = runtime();
    let bond = GradedSpace::new(
        symtn::sector::U1FusionRule,
        [
            (symtn::sector::U1Irrep::new(0).unwrap(), 2),
            (symtn::sector::U1Irrep::new(1).unwrap(), 1),
            (symtn::sector::U1Irrep::new(-2).unwrap(), 2),
        ],
    )
    .unwrap()
    .dual()
    .unwrap();
    assert!(bond.is_dual());
    let q = |charge| symtn::sector::U1Irrep::new(charge).unwrap();
    let source: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (q(0), &[4.0, 9.0][..]),
            (q(-1), &[0.25][..]),
            (q(2), &[16.0, 1.0][..]),
        ]),
    )
    .unwrap();

    let root = source.map_diagonal(engine, f64::sqrt).unwrap();
    let expected: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (q(0), &[2.0, 3.0][..]),
            (q(-1), &[0.5][..]),
            (q(2), &[4.0, 1.0][..]),
        ]),
    )
    .unwrap();
    assert_eq!(root.codomain(), vec![bond.clone()]);
    assert_eq!(root.domain(), vec![bond.clone()]);
    assert_eq!(
        root.diagview(engine).unwrap(),
        expected.diagview(engine).unwrap()
    );
    assert_eq!(
        bits_f64(root.materialize(engine).unwrap().dense_data().unwrap()),
        bits_f64(expected.materialize(engine).unwrap().dense_data().unwrap())
    );

    let reciprocal = source.map_diagonal(engine, |value| 1.0 / value).unwrap();
    let expected: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (q(0), &[0.25, 1.0 / 9.0][..]),
            (q(-1), &[4.0][..]),
            (q(2), &[0.0625, 1.0][..]),
        ]),
    )
    .unwrap();
    assert_eq!(
        bits_f64(
            reciprocal
                .materialize(engine)
                .unwrap()
                .dense_data()
                .unwrap()
        ),
        bits_f64(expected.materialize(engine).unwrap().dense_data().unwrap())
    );

    // Complex payload: `f` decides the branch; `Complex64::sqrt` is principal.
    let source: TensorMap<_, Complex64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (
                q(0),
                &[Complex64::new(-1.0, 0.0), Complex64::new(4.0, 0.0)][..],
            ),
            (q(-1), &[Complex64::new(0.0, 2.0)][..]),
            (
                q(2),
                &[Complex64::new(9.0, 0.0), Complex64::new(-4.0, 0.0)][..],
            ),
        ]),
    )
    .unwrap();
    let root = source.map_diagonal(engine, |value| value.sqrt()).unwrap();
    let expected = [
        Complex64::new(0.0, 1.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(3.0, 0.0),
        Complex64::new(0.0, 2.0),
    ];
    let actual: Vec<_> = root
        .diagview(engine)
        .unwrap()
        .into_iter()
        .flat_map(|entry| entry.values)
        .collect();
    let sorted = |mut values: Vec<Complex64>| {
        values.sort_by(|a, b| (a.re, a.im).partial_cmp(&(b.re, b.im)).unwrap());
        values
    };
    let (actual, expected) = (sorted(actual), sorted(expected.to_vec()));
    for (value, expected) in actual.iter().zip(&expected) {
        assert!((value - expected).norm() < 1e-15, "{value} != {expected}");
    }
}

#[test]
fn map_diagonal_on_su2_repeats_each_value_over_its_carrier_dimension() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // What: `f` acts on the reduced values once per degeneracy index, and the
    // physical-basis expansion repeats each result `2j + 1` times on the
    // diagonal. Oracle: the hand-listed physical diagonal.
    let runtime = runtime();
    let j = su2_irrep;
    let bond = GradedSpace::new(su2_rule(), [(j(0), 2), (j(1), 1), (j(2), 2)]).unwrap();
    let source: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (j(0), &[4.0, 9.0][..]),
            (j(1), &[0.25][..]),
            (j(2), &[16.0, 1.0][..]),
        ]),
    )
    .unwrap();
    let root = source.map_diagonal(engine, f64::sqrt).unwrap();
    let expected: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[
            (j(0), &[2.0, 3.0][..]),
            (j(1), &[0.5][..]),
            (j(2), &[4.0, 1.0][..]),
        ]),
    )
    .unwrap();
    assert_eq!(
        root.diagview(engine).unwrap(),
        expected.diagview(engine).unwrap()
    );
    assert_eq!(
        bits_f64(root.materialize(engine).unwrap().dense_data().unwrap()),
        bits_f64(expected.materialize(engine).unwrap().dense_data().unwrap())
    );

    let physical = root.to_physical_dense(engine).unwrap();
    assert_eq!(physical.shape, vec![10, 10]);
    let mut diagonal = Vec::new();
    for row in 0..10 {
        for col in 0..10 {
            let value = physical.data[row + 10 * col];
            if row == col {
                diagonal.push(value);
            } else {
                assert_eq!(value, 0.0, "off-diagonal ({row}, {col})");
            }
        }
    }
    diagonal.sort_by(f64::total_cmp);
    let mut expected = vec![2.0, 3.0, 0.5, 0.5, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0];
    expected.sort_by(f64::total_cmp);
    for (value, expected) in diagonal.iter().zip(&expected) {
        assert!((value - expected).abs() < 1e-14, "{value} != {expected}");
    }
}

#[test]
fn diagonal_pow_on_host_is_the_elementwise_ieee_power() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // What: Host `diagonal_pow(p)` is `x.powf(p)` of every stored value on the
    // receiver's bond, an exact zero included (IEEE, no tolerance cut), and a
    // negative value takes an integer power; `f32` is raised in `f64` and
    // rounded once, and a complex payload on the real line is raised as a
    // real. Oracle: `map_diagonal` with `f64::powf`, bitwise, and the IEEE
    // `pow(±0, p)` literals.
    let runtime = runtime();
    let q = |charge| symtn::sector::U1Irrep::new(charge).unwrap();
    let bond = GradedSpace::new(symtn::sector::U1FusionRule, [(q(0), 3), (q(1), 2)])
        .unwrap()
        .dual()
        .unwrap();
    let source: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[(q(0), &[4.0, 0.3, 0.0][..]), (q(-1), &[1e-300, 7.0][..])]),
    )
    .unwrap();
    for p in [0.5, -1.0, -0.5] {
        let power = source.diagonal_pow(engine, p).unwrap();
        let oracle = source.map_diagonal(engine, |x| x.powf(p)).unwrap();
        assert_eq!(power.codomain(), vec![bond.clone()]);
        assert_eq!(power.domain(), vec![bond.clone()]);
        let (power, oracle) = (
            power.diagview(engine).unwrap(),
            oracle.diagview(engine).unwrap(),
        );
        for (power, oracle) in power.iter().zip(&oracle) {
            assert_eq!(power.sector, oracle.sector);
            assert_eq!(bits_f64(&power.values), bits_f64(&oracle.values));
        }
    }
    // `f32` is raised in `f64` and rounded once, not raised in `f32`.
    let single: TensorMap<_, f32> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[(q(0), &[4.0, 0.3, 0.0][..]), (q(-1), &[1e-30, 7.0][..])]),
    )
    .unwrap();
    let p = -0.5;
    let power = single.diagonal_pow(engine, p).unwrap();
    let oracle = single
        .map_diagonal(engine, |x| (f64::from(x).powf(p)) as f32)
        .unwrap();
    for (power, oracle) in power
        .diagview(engine)
        .unwrap()
        .iter()
        .zip(&oracle.diagview(engine).unwrap())
    {
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&power.values), bits(&oracle.values));
    }
    // A complex payload on the real line, a negative value under integer `p`.
    let c = |re| Complex64::new(re, 0.0);
    let complex: TensorMap<_, Complex64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        [
            (q(0), vec![c(4.0), c(-2.0), c(0.3)]),
            (q(-1), vec![c(-0.5), c(7.0)]),
        ],
    )
    .unwrap();
    for p in [-1.0, 3.0] {
        let power = complex.diagonal_pow(engine, p).unwrap();
        let oracle = complex.map_diagonal(engine, |z| c(z.re.powf(p))).unwrap();
        for (power, oracle) in power
            .diagview(engine)
            .unwrap()
            .iter()
            .zip(&oracle.diagview(engine).unwrap())
        {
            let bits = |values: &[Complex64]| {
                values
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&power.values), bits(&oracle.values));
        }
    }
    let mut at_zero = |p: f64, zero: f64| {
        let d: TensorMap<_, f64> = TensorMap::diagonal(
            engine,
            &runtime,
            &bond,
            spectra(&[(q(0), &[zero, -2.0, 1.0][..]), (q(-1), &[2.0, 4.0][..])]),
        )
        .unwrap();
        d.diagonal_pow(engine, p).unwrap().diagview(engine).unwrap()[0]
            .values
            .clone()
    };
    assert_eq!(at_zero(-1.0, 0.0), [f64::INFINITY, -0.5, 1.0]);
    assert_eq!(at_zero(-1.0, -0.0), [f64::NEG_INFINITY, -0.5, 1.0]);
    assert_eq!(at_zero(2.0, 0.0), [0.0, 4.0, 1.0]);
    assert_eq!(at_zero(0.0, 0.0), [1.0, 1.0, 1.0]);
}

#[test]
fn diagonal_pow_on_host_refuses_what_the_tracked_power_refuses() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // What: a non-finite power, a negative value under a non-integer power,
    // a complex value off the real line and dense storage are
    // `InvalidArgument`, as on `Tracked` storage. Oracle: the error variant.
    let runtime = runtime();
    let q = |charge| symtn::sector::U1Irrep::new(charge).unwrap();
    let bond = GradedSpace::new(symtn::sector::U1FusionRule, [(q(0), 2)]).unwrap();
    let real: TensorMap<_, f64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        spectra(&[(q(0), &[4.0, -1.0][..])]),
    )
    .unwrap();
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5, -0.5] {
        assert!(matches!(
            real.diagonal_pow(engine, p),
            Err(symtn::typed::Error::InvalidArgument(_))
        ));
    }
    let complex: TensorMap<_, Complex64> = TensorMap::diagonal(
        engine,
        &runtime,
        &bond,
        [(
            q(0),
            vec![Complex64::new(4.0, 0.0), Complex64::new(1.0, 1.0)],
        )],
    )
    .unwrap();
    assert!(matches!(
        complex.diagonal_pow(engine, 2.0),
        Err(symtn::typed::Error::InvalidArgument(_))
    ));
    let dense: TensorMap<_, f64> =
        TensorMap::isomorphism(engine, &runtime, [&bond], [&bond]).unwrap();
    assert!(matches!(
        dense.diagonal_pow(engine, 2.0),
        Err(symtn::typed::Error::InvalidArgument(_))
    ));
}
