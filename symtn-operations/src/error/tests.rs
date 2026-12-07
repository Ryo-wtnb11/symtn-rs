use std::error::Error as _;

use super::*;

// A chain printer shows each message once only if a wrapper names its
// own layer and leaves the cause to `source()`.
#[test]
fn core_and_dense_wrappers_name_their_layer_and_expose_the_cause() {
    let core = CoreError::DimensionMismatch {
        expected: 2,
        actual: 3,
    };
    let error = OperationError::Core(core.clone());
    assert_eq!(error.to_string(), "invalid tensor structure");
    assert_eq!(
        error.source().and_then(|e| e.downcast_ref::<CoreError>()),
        Some(&core)
    );

    let dense = DenseError::ElementCountOverflow;
    let error = OperationError::Dense(dense.clone());
    assert_eq!(error.to_string(), "dense backend failed");
    assert_eq!(
        error.source().and_then(|e| e.downcast_ref::<DenseError>()),
        Some(&dense)
    );
}

// Canary against `OperationError` regrowing past the clippy
// `result_large_err` threshold: `MissingBlockKey` boxes `BlockKey` and the
// `TreeTransformOperation` payload on `Unsupported{FusionStyle,
// BraidingStyle,TreeTransformScope}` is boxed, keeping every
// `Result<_, OperationError>` return pointer-cheap on the hot paths that
// propagate it with `?`.
#[test]
fn operation_error_size_has_not_silently_grown() {
    assert!(std::mem::size_of::<OperationError>() <= 128);
}
