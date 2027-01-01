use symtn_core::{CategoryFailure, FusionAlgebraError};
use symtn_tensors::OperationError;
use wrapped::{chain, Layered};

use crate::factorize::CheckedGenericFactorPlanError;

#[path = "../../../tests/support/error_chain.rs"]
mod wrapped;

// What: a wrapper prints its cause once and its `source` continues below it.
#[test]
fn wrappers_print_each_message_once() {
    type Plan = CheckedGenericFactorPlanError<Layered>;

    let operation = OperationError::FusionAlgebra(Box::new(FusionAlgebraError::CategoryFailure(
        CategoryFailure::new(Layered),
    )));
    assert_eq!(chain(&Plan::Provider(Layered)), "middle / root");
    assert_eq!(
        chain(&Plan::Operation(operation)),
        "fusion category failed: middle / root"
    );
}
