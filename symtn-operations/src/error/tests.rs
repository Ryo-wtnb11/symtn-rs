use super::*;
use symtn_core::CategoryFailure;
use wrapped::{chain, Layered};

#[path = "../../../tests/support/error_chain.rs"]
mod wrapped;

// What: a wrapper prints its cause once and its `source` continues below it.
#[test]
fn wrappers_print_each_message_once() {
    let core = CoreError::DimensionMismatch {
        expected: 2,
        actual: 3,
    };
    let dense = DenseError::ElementCountOverflow;
    let algebra = FusionAlgebraError::CategoryFailure(CategoryFailure::new(Layered));
    for (error, want) in [
        (OperationError::Core(core.clone()), core.to_string()),
        (OperationError::Dense(dense.clone()), dense.to_string()),
        (
            OperationError::FusionAlgebra(Box::new(algebra)),
            "fusion category failed: middle / root".into(),
        ),
    ] {
        assert_eq!(chain(&error), want);
    }
}
