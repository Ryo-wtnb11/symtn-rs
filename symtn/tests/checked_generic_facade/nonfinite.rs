use super::*;

use crate::nonfinite_factor_input;
use nonfinite_factor_input::assert_finite_input_refusals;

/// The dense and compact diagonal endomorphisms of `leg` whose last block
/// (`X`) carries `bad`; the dense one off the diagonal, so a finite first
/// block does not hide it.
fn cases<D: symtn::typed::TensorScalar>(
    runtime: &Runtime,
    leg: &GradedSpace<CheckedOnlyToy>,
    bad: D,
    one: D,
    zero: D,
) -> [TensorMap<CheckedOnlyToy, D>; 2] {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let dense = TensorMap::from_subblock_fn(engine, runtime, [leg], [leg], |trees, index| {
        match (
            *trees.coupled() == Label::X && index == [1, 0],
            index[0] == index[1],
        ) {
            (true, _) => bad,
            (false, true) => one,
            (false, false) => zero,
        }
    })
    .unwrap();
    let diagonal = TensorMap::diagonal(
        engine,
        runtime,
        leg,
        [
            SectorSpectrum {
                sector: Label::Vacuum,
                values: vec![one, one],
            },
            SectorSpectrum {
                sector: Label::X,
                values: vec![one, bad],
            },
        ],
    )
    .unwrap();
    [dense, diagonal]
}

/// `pinv` refuses the nonfinite singular values with its typed error for
/// every `rcond`, after validating `rcond` itself.
fn assert_pinv_refusals<D: symtn::typed::AdvancedLinalgScalar>(
    engine: &mut symtn_dense::CpuEngine,
    t: &TensorMap<CheckedOnlyToy, D>,
    case: &str,
) {
    for rcond in [0.0, 0.5] {
        match t.pinv(engine, &[0], &[1], rcond) {
            Err(GenericTensorError::Facade(symtn::typed::Error::Operation(error))) => {
                assert_eq!(
                    *error,
                    symtn::typed::OperationError::InvalidArgument {
                        message: "pinv singular values must be finite"
                    },
                    "{case} pinv rcond {rcond}"
                )
            }
            other => panic!(
                "{case} pinv rcond {rcond}: expected the finite-input refusal, got {:?}",
                other.map(drop)
            ),
        }
    }
    match t.pinv(engine, &[0], &[1], -1.0) {
        Err(GenericTensorError::Facade(symtn::typed::Error::InvalidArgument(message))) => {
            assert!(message.contains("rcond"), "{case}: {message}")
        }
        other => panic!(
            "{case}: expected the rcond error, got {:?}",
            other.map(drop)
        ),
    }
}

/// Checked Generic factorizations and `pinv` refuse nonfinite input through
/// the shared finite-input stage, dense and compact diagonal, every payload
/// dtype; the multiplicity-free counterpart is `non_finite_matrix.rs`.
#[test]
fn checked_generic_factorizations_refuse_nonfinite_input() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(CheckedOnlyToy::new(0));
    let leg =
        GradedSpace::try_new(Arc::clone(&provider), [(Label::Vacuum, 2), (Label::X, 2)]).unwrap();
    macro_rules! cells {
        ($bads:expr, $one:expr, $zero:expr) => {
            for bad in $bads {
                for (storage, t) in ["dense", "diagonal"]
                    .into_iter()
                    .zip(cases(&runtime, &leg, bad, $one, $zero))
                {
                    let case = format!("{storage} {bad}");
                    assert_finite_input_refusals(nonfinite_factor_errors!(engine, &t), &case);
                    assert_pinv_refusals(engine, &t, &case);
                }
            }
        };
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let [dense, _] = cases(&runtime, &leg, bad, 1.0, 0.0);
        // The lazy adjoints checked mode accepts: polar reads the parent,
        // null runs the opposite null space of the parent.
        let adjoint = dense.adjoint(engine).unwrap();
        let errors = vec![
            (
                "polar",
                nonfinite_factor_input::refusal(
                    &adjoint.left_polar(engine, &[0], &[1]).unwrap_err(),
                ),
            ),
            (
                "polar",
                nonfinite_factor_input::refusal(
                    &adjoint.right_polar(engine, &[0], &[1]).unwrap_err(),
                ),
            ),
            (
                "null",
                nonfinite_factor_input::refusal(
                    &adjoint.left_null(engine, &[0], &[1]).unwrap_err(),
                ),
            ),
            (
                "null",
                nonfinite_factor_input::refusal(
                    &adjoint.right_null(engine, &[0], &[1]).unwrap_err(),
                ),
            ),
        ];
        assert_finite_input_refusals(errors, &format!("lazy adjoint {bad}"));
    }
    cells!([f64::NAN, f64::INFINITY, f64::NEG_INFINITY], 1.0, 0.0);
    cells!([f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 1.0, 0.0);
    cells!(
        [
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(0.0, f64::INFINITY),
            Complex64::new(f64::NEG_INFINITY, 1.0),
        ],
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0)
    );
    cells!(
        [
            Complex32::new(f32::NAN, 0.0),
            Complex32::new(0.0, f32::INFINITY),
            Complex32::new(f32::NEG_INFINITY, 1.0),
        ],
        Complex32::new(1.0, 0.0),
        Complex32::new(0.0, 0.0)
    );
}
