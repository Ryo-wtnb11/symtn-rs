//! The destination forms of an index-notation macro against its new tensor.

/// Writes a product with `=` over NaN, and with `+=` and `-=` onto other
/// values, in place, and compares with the new tensor of `:=` and `axpby`.
macro_rules! check_destinations {
    ($contract:ident, $engine:expr, $d:ty, [$($labels:tt)*], $($product:tt)*) => {{
        let what = stringify!($($product)*);
        let new = $contract!($engine, [$($labels)*] := $($product)*).unwrap();
        let new = new.materialize($engine).unwrap();
        let one = <$d>::from(1.0);
        let mut out = new.scale($engine, <$d>::from(f64::NAN)).unwrap();
        $contract!($engine, out[$($labels)*] = $($product)*).unwrap();
        crate::numerics::assert_nonzero_slices_close(
            what,
            out.dense_data().unwrap(),
            new.dense_data().unwrap(),
            8,
        );

        let old = new.scale($engine, <$d>::from(0.25)).unwrap();
        for alpha in [one, -one] {
            let mut out = old.scale($engine, one).unwrap();
            let payload = out.dense_data().unwrap().as_ptr();
            if alpha == one {
                $contract!($engine, out[$($labels)*] += $($product)*).unwrap();
            } else {
                $contract!($engine, out[$($labels)*] -= $($product)*).unwrap();
            }
            assert_eq!(out.dense_data().unwrap().as_ptr(), payload);
            let want = new.axpby($engine, alpha, &old, one).unwrap();
            let (got, want) = (out.dense_data().unwrap(), want.dense_data().unwrap());
            crate::numerics::assert_nonzero_slices_close(what, got, want, 8);
        }
    }};
}
