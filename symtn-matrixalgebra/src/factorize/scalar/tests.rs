use super::*;
use num_complex::Complex32;

fn refused<D: FactorScalar>(values: &[D]) -> bool {
    require_finite_factor_input(values, FactorFamily::Qr)
        == Err(nonfinite_factor_input(FactorFamily::Qr))
}

/// A non-finite component is refused wherever the chunked scan meets it:
/// first and last element of a full chunk, a later chunk, and the
/// remainder after the last full chunk.
#[test]
fn every_chunk_position_of_a_nonfinite_component_is_refused() {
    let len = 2 * FINITE_SCAN_CHUNK + 7;
    let positions = [
        0,
        FINITE_SCAN_CHUNK - 1,
        FINITE_SCAN_CHUNK,
        len - 7,
        len - 1,
    ];
    assert!(!refused(&vec![1.0f64; len]));
    assert!(!refused(&vec![Complex64::new(1.0, -1.0); len]));
    for &at in &positions {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut real = vec![1.0f64; len];
            real[at] = bad;
            assert!(refused(&real), "f64 {bad} at {at}");
            let mut single = vec![1.0f32; len];
            single[at] = bad as f32;
            assert!(refused(&single), "f32 {bad} at {at}");
            for value in [Complex64::new(bad, 0.0), Complex64::new(0.0, bad)] {
                let mut complex = vec![Complex64::new(1.0, -1.0); len];
                complex[at] = value;
                assert!(refused(&complex), "c64 {value} at {at}");
            }
            for value in [
                Complex32::new(bad as f32, 0.0),
                Complex32::new(0.0, bad as f32),
            ] {
                let mut complex = vec![Complex32::new(1.0, -1.0); len];
                complex[at] = value;
                assert!(refused(&complex), "c32 {value} at {at}");
            }
        }
    }
}

/// Every finite component passes, including the extremes where `x * 0`
/// must still be zero: the largest magnitude, a subnormal and `-0.0`.
#[test]
fn extreme_finite_components_are_accepted() {
    let len = 2 * FINITE_SCAN_CHUNK + 7;
    let real: Vec<f64> = [f64::MAX, -f64::MAX, f64::MIN_POSITIVE / 4.0, -0.0, 0.0]
        .into_iter()
        .cycle()
        .take(len)
        .collect();
    assert!(!refused(&real));
    let single: Vec<f32> = [f32::MAX, -f32::MAX, f32::MIN_POSITIVE / 4.0, -0.0, 0.0]
        .into_iter()
        .cycle()
        .take(len)
        .collect();
    assert!(!refused(&single));
    let complex: Vec<Complex64> = real
        .iter()
        .zip(real.iter().rev())
        .map(|(&re, &im)| Complex64::new(re, im))
        .collect();
    assert!(!refused(&complex));
    let complex: Vec<Complex32> = single
        .iter()
        .zip(single.iter().rev())
        .map(|(&re, &im)| Complex32::new(re, im))
        .collect();
    assert!(!refused(&complex));
}
