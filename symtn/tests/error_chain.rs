//! What: every facade error wrapper names only its own layer, so a reporter
//! that walks `source()` prints each message of the chain exactly once.

use std::error::Error as StdError;

use symtn::error::{
    BatchError, CheckedGenericPlanError, CheckedGenericStructureError,
    CheckedGenericTensorProductError, CoreError, FusionAlgebraError, OperationError,
};
use symtn::sector::{SectorId, U1Irrep};
use symtn::Error;

/// The chain as a standard reporter prints it: each `Display`, outermost
/// first.
fn chain(error: &(dyn StdError + 'static)) -> Vec<String> {
    std::iter::successors(Some(error), |&error| error.source())
        .map(ToString::to_string)
        .collect()
}

fn u1(charge: i32) -> SectorId {
    SectorId::from(U1Irrep::new(charge).unwrap())
}

fn core() -> CoreError {
    CoreError::DimensionMismatch {
        expected: 3,
        actual: 5,
    }
}

/// `error`'s chain shows `root`'s message exactly once, at its end.
fn assert_printed_once(error: &(dyn StdError + 'static), root: &dyn StdError) {
    let messages = chain(error);
    let root = root.to_string();
    let printed = messages.join(": ");
    assert_eq!(printed.matches(&root).count(), 1, "{printed}");
    assert_eq!(messages.last(), Some(&root), "{printed}");
}

#[test]
fn facade_wrappers_print_each_message_once() {
    let operation = OperationError::from(core());
    let algebra = FusionAlgebraError::FusionNotRepresentable {
        left: u1(i32::MAX),
        right: u1(1),
    };
    let cases: Vec<(Error, Box<dyn StdError>)> = vec![
        (Error::Core(Box::new(core())), Box::new(core())),
        (
            Error::Operation(Box::new(operation.clone())),
            Box::new(core()),
        ),
        (
            Error::FusionAlgebra(Box::new(algebra.clone())),
            Box::new(algebra),
        ),
    ];
    for (error, root) in &cases {
        assert_printed_once(error, root.as_ref());
    }
    assert_eq!(
        chain(&Error::Operation(Box::new(operation))),
        [
            "tensor operation failed",
            "invalid tensor structure",
            "dimension mismatch: expected 3, got 5"
        ]
    );
}

#[test]
fn batch_wrappers_print_each_message_once() {
    let inner = Error::InvalidArgument("bad axis".into());
    let solver = BatchError::Solver {
        block: 2,
        source: inner.clone(),
    };
    assert_printed_once(&solver, &inner);
    assert_eq!(
        solver.to_string(),
        "solver failed on coupled-sector block 2"
    );

    // `Operation` is the eager error itself, as that operation reports it.
    let operation = BatchError::Operation(Error::Operation(Box::new(core().into())));
    assert_eq!(
        chain(&operation),
        chain(&Error::Operation(Box::new(core().into())))
    );
    assert_printed_once(&operation, &core());
}

#[test]
fn generic_wrappers_print_each_message_once() {
    type Never = std::convert::Infallible;
    let cases = [
        (
            Error::CheckedGenericStructure(
                CheckedGenericStructureError::<Never>::Core(core()).into(),
            ),
            "checked Generic structure admission failed",
        ),
        (
            Error::CheckedGenericPlan(CheckedGenericPlanError::<Never>::Core(core()).into()),
            "checked Generic operation plan failed",
        ),
        (
            Error::CheckedGenericTensorProduct(
                CheckedGenericTensorProductError::<Never>::Core(core()).into(),
            ),
            "checked Generic tensor product failed",
        ),
    ];
    for (error, message) in &cases {
        assert_eq!(error.to_string(), *message);
        assert_printed_once(error, &core());
    }
}
