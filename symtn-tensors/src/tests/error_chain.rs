use symtn_core::{CategoryFailure, CoreError, FusionAlgebraError};
use wrapped::{chain, Layered};

use crate::{CheckedGenericPlanError, OperationError, PhysicalConversionError};

#[path = "../../../tests/support/error_chain.rs"]
mod wrapped;

// What: a wrapper prints its cause once and its `source` continues below it.
#[test]
fn wrappers_print_each_message_once() {
    type Plan = CheckedGenericPlanError<Layered>;
    type Physical = PhysicalConversionError<Layered>;

    let core = CoreError::DimensionMismatch {
        expected: 1,
        actual: 2,
    };
    let operation = || {
        OperationError::FusionAlgebra(Box::new(FusionAlgebraError::CategoryFailure(
            CategoryFailure::new(Layered),
        )))
    };
    for (error, want) in [
        (chain(&Plan::Core(core.clone())), core.to_string()),
        (chain(&Plan::Provider(Layered)), "middle / root".into()),
        (
            chain(&Plan::Operation(operation())),
            "fusion category failed: middle / root".into(),
        ),
        (chain(&Physical::Provider(Layered)), "middle / root".into()),
        (
            chain(&Physical::Operation(operation())),
            "fusion category failed: middle / root".into(),
        ),
    ] {
        assert_eq!(error, want);
    }
}
