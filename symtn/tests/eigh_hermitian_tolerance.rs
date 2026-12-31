//! The eigh Hermiticity admission at its default and an explicit tolerance,
//! through every multiplicity-free Host entry: dense and compact
//! diagonal `eigh_vals`/`eigh_full`, and the stacked `eigh_full`. The
//! checked Generic counterpart is in `checked_generic_facade/eig.rs`.

use num_complex::Complex64;
use symtn::error::{BatchError, MemberFault};
use symtn::sector::{charge, U1};
use symtn::{GradedSpace, HermitianTol, StackedTensor, Tensor};

fn leg() -> GradedSpace<U1> {
    GradedSpace::new(U1, [(charge(0), 2)]).unwrap()
}

/// `[[1, δ], [0, 2]]`: Hermitian to relative tolerance `tol` exactly when
/// `|δ|/√2 ≤ tol·√(5 + δ²)` (independent hand calculation).
/// The tests use the small-δ threshold `tol·√10` with a 3% margin.
fn dense(delta: f64) -> Tensor<U1, f64> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let leg = leg();
    Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, index| match index {
        [0, 0] => 1.0,
        [1, 0] => delta,
        [1, 1] => 2.0,
        _ => 0.0,
    })
    .unwrap()
}

/// `diag(1 + iδ, 2)`: Hermitian to `tol` when `|δ| ≤ tol·√(5 + δ²)`.
/// The tests use the small-δ threshold `tol·√5` with a 3% margin.
fn diagonal(delta: f64) -> Tensor<U1, Complex64> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    Tensor::diagonal(
        engine,
        &leg(),
        [(
            charge(0),
            vec![Complex64::new(1.0, delta), Complex64::new(2.0, 0.0)],
        )],
    )
    .unwrap()
}

fn admits<D>(t: &Tensor<U1, D>, tol: HermitianTol) -> bool
where
    D: symtn::bounds::FactorizationScalar,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    let vals = t.eigh_vals(engine, &[0], &[1], tol);
    let full = t.eigh_full(engine, &[0], &[1], tol);
    assert_eq!(vals.is_ok(), full.is_ok());
    let cut = t.eigh_trunc(engine, &[0], &[1], tol, &symtn::Truncation::rank(1));
    assert_eq!(cut.err(), vals.as_ref().err().cloned());
    if let Err(error) = vals {
        assert!(
            matches!(
                &error,
                symtn::Error::Operation(operation) if matches!(
                    **operation,
                    symtn::error::OperationError::InvalidArgument {
                        message: "eigh requires Hermitian coupled-sector blocks"
                    }
                )
            ),
            "{error:?}"
        );
        return false;
    }
    true
}

#[test]
fn the_default_admits_up_to_eps_three_quarters_relative() {
    let tol = f64::EPSILON.powf(0.75);
    for (factor, admitted) in [(0.97, true), (1.03, false)] {
        let dense = dense(factor * tol * 10.0_f64.sqrt());
        assert_eq!(admits(&dense, HermitianTol::DEFAULT), admitted);
        let diagonal = diagonal(factor * tol * 5.0_f64.sqrt());
        assert_eq!(admits(&diagonal, HermitianTol::DEFAULT), admitted);
    }
}

#[test]
fn an_explicit_tolerance_replaces_the_default() {
    for tol in [64.0 * f64::EPSILON, 1.0e-3] {
        let explicit = HermitianTol::relative(tol);
        for (factor, admitted) in [(0.97, true), (1.03, false)] {
            let dense = dense(factor * tol * 10.0_f64.sqrt());
            assert_eq!(admits(&dense, explicit), admitted, "dense {tol:e} {factor}");
            let diagonal = diagonal(factor * tol * 5.0_f64.sqrt());
            assert_eq!(
                admits(&diagonal, explicit),
                admitted,
                "diagonal {tol:e} {factor}"
            );
        }
    }
}

#[test]
fn a_stack_takes_the_tolerance_of_each_call() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let tol = 1.0e-3;
    let near = dense(0.5 * tol * 10.0_f64.sqrt());
    let stack = StackedTensor::pack(&[near]).unwrap();
    assert!(stack
        .eigh_full(engine, &[0], &[1], HermitianTol::relative(tol))
        .is_ok());
    assert!(matches!(
        stack.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT),
        Err(BatchError::MemberRejected { members }) if members == [(0, MemberFault::NotHermitian)]
    ));
}

#[test]
fn an_invalid_tolerance_is_rejected_by_every_entry_that_takes_it() {
    // What: `HermitianTol::relative` takes any value; dense and diagonal
    // eager eigh and the stacked one reject an out-of-domain one, also on
    // exactly Hermitian input.
    let engine = &mut symtn_dense::CpuEngine::serial();
    let is_tol_error = |error: &symtn::Error| {
        matches!(
            error,
            symtn::Error::Operation(operation) if matches!(
                **operation,
                symtn::error::OperationError::InvalidArgument {
                    message: "hermitian_tol must be finite and non-negative"
                }
            )
        )
    };
    let hermitian = dense(0.0);
    let compact = diagonal(0.0);
    let stack = StackedTensor::pack(std::slice::from_ref(&hermitian)).unwrap();
    for invalid in [-1.0e-12, f64::NAN, f64::INFINITY] {
        let tol = HermitianTol::relative(invalid);
        let error = hermitian.eigh_vals(engine, &[0], &[1], tol).unwrap_err();
        assert!(is_tol_error(&error), "{error:?}");
        let error = hermitian.eigh_full(engine, &[0], &[1], tol).unwrap_err();
        assert!(is_tol_error(&error), "{error:?}");
        let error = compact.eigh_full(engine, &[0], &[1], tol).unwrap_err();
        assert!(is_tol_error(&error), "{error:?}");
        let Err(BatchError::Operation(error)) = stack.eigh_full(engine, &[0], &[1], tol) else {
            panic!("a stack takes no invalid tolerance")
        };
        assert!(is_tol_error(&error), "{error:?}");
    }
}

/// exp's spectral-route predicate (64·eps) is looser than eigh's default
/// admission in single precision (`eps^(3/4) < 64·eps` for f32), so a block
/// in between takes the spectral route and must still be admitted there.
#[test]
fn single_precision_exp_admits_what_its_route_predicate_sends_to_eigh() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let leg = leg();
    // Relative residual 7e-6: above eps(f32)^(3/4) = 6.4e-6, below
    // 64·eps(f32) = 7.6e-6.
    let delta = (7.0e-6 * 10.0_f64.sqrt()) as f32;
    let t: Tensor<_, f32> =
        Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, index| match index {
            [0, 0] => 1.0,
            [1, 0] => delta,
            [1, 1] => 2.0,
            _ => 0.0,
        })
        .unwrap();
    assert!(
        matches!(t.eigh_vals(engine, &[0], &[1], HermitianTol::DEFAULT), Err(symtn::Error::Operation(e)) if matches!(*e, symtn::error::OperationError::InvalidArgument { message } if message.contains("Hermitian coupled-sector blocks")))
    );
    let exp = t.exp(engine, &[0], &[1]).unwrap();
    assert!(exp
        .materialize(engine)
        .unwrap()
        .dense_data()
        .unwrap()
        .iter()
        .all(|value| value.is_finite()));
}
