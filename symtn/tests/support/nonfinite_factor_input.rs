/// Every factorization of `$t` (an endomorphism) as `(family, error text)`,
/// for inputs that must all be refused by the shared finite-input stage.
macro_rules! nonfinite_factor_errors {
    ($engine:ident, $t:expr) => {{
        let t = $t;
        let rows: &[usize] = &[0];
        let cols: &[usize] = &[1];
        let all = symtn::Truncation::full();
        let text = |result: Result<(), symtn::Error>| result.unwrap_err().to_string();
        vec![
            ("svd", text(t.svd_vals($engine, rows, cols).map(drop))),
            ("svd", text(t.svd_compact($engine, rows, cols).map(drop))),
            ("svd", text(t.svd_full($engine, rows, cols).map(drop))),
            ("qr", text(t.qr_compact($engine, rows, cols).map(drop))),
            ("qr", text(t.qr_full($engine, rows, cols).map(drop))),
            ("lq", text(t.lq_compact($engine, rows, cols).map(drop))),
            ("lq", text(t.lq_full($engine, rows, cols).map(drop))),
            ("null", text(t.left_null($engine, rows, cols).map(drop))),
            ("null", text(t.right_null($engine, rows, cols).map(drop))),
            ("polar", text(t.left_polar($engine, rows, cols).map(drop))),
            ("polar", text(t.right_polar($engine, rows, cols).map(drop))),
            (
                "eigh",
                text(
                    t.eigh_vals($engine, rows, cols, symtn::HermitianTol::DEFAULT)
                        .map(drop),
                ),
            ),
            (
                "eigh",
                text(
                    t.eigh_full($engine, rows, cols, symtn::HermitianTol::DEFAULT)
                        .map(drop),
                ),
            ),
            ("eig", text(t.eig_vals($engine, rows, cols).map(drop))),
            ("eig", text(t.eig_full($engine, rows, cols).map(drop))),
            (
                "eigh",
                text(
                    t.eigh_trunc($engine, rows, cols, symtn::HermitianTol::DEFAULT, &all)
                        .map(drop),
                ),
            ),
            (
                "eig",
                text(t.eig_trunc($engine, rows, cols, &all).map(drop)),
            ),
        ]
    }};
}

/// Asserts that every entry of [`nonfinite_factor_errors`] is its family's
/// documented finite-input refusal, in either fusion mode.
pub(crate) fn assert_finite_input_refusals(errors: Vec<(&str, String)>, case: &str) {
    for (family, error) in errors {
        assert_eq!(
            error,
            format!("{family} input components must be finite"),
            "{case}"
        );
    }
}
