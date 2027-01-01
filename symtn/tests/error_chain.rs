//! What: every facade wrapper prints its cause once, with the context that
//! tells where it arose, and its `source` continues below the cause.

use symtn::error::{
    BatchError, CheckedGenericTensorProductError, CoreError, DecodeError, EncodeError,
    FusionAlgebraError, OperationError,
};
use symtn::sector::CategoryFailure;
use symtn::Error;

use crate::wrapped::{chain, Layered};

#[test]
fn wrappers_print_each_message_once() {
    type Product = CheckedGenericTensorProductError<Layered>;
    type Encode = EncodeError<Layered, Layered>;
    type Decode = DecodeError<Layered, Layered>;

    let core = CoreError::DimensionMismatch {
        expected: 3,
        actual: 5,
    };
    let algebra = || FusionAlgebraError::CategoryFailure(CategoryFailure::new(Layered));
    let operation = || OperationError::FusionAlgebra(Box::new(algebra()));
    let solver = BatchError::Solver {
        block: 2,
        source: Error::External(Layered.into()),
    };
    for (error, want) in [
        (
            chain(&Error::Core(Box::new(core.clone()))),
            core.to_string(),
        ),
        (
            chain(&Error::Operation(Box::new(operation()))),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&Error::FusionAlgebra(Box::new(algebra()))),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&Error::CheckedGenericStructure(Layered.into())),
            "middle / root".into(),
        ),
        (
            chain(&Error::CheckedGenericPlan(Layered.into())),
            "middle / root".into(),
        ),
        (
            chain(&Error::CheckedGenericTensorProduct(Layered.into())),
            "middle / root".into(),
        ),
        (
            chain(&Error::External(Layered.into())),
            "middle / root".into(),
        ),
        (chain(&Product::Core(core.clone())), core.to_string()),
        (chain(&Product::Provider(Layered)), "middle / root".into()),
        (
            chain(&Product::Operation(operation())),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&solver),
            "solver failed on coupled-sector block 2: middle / root".into(),
        ),
        (
            chain(&BatchError::Operation(Error::External(Layered.into()))),
            "middle / root".into(),
        ),
        (
            chain(&Encode::Codec(Layered)),
            "persistence codec error: middle / root".into(),
        ),
        (
            chain(&Encode::Provider(Layered)),
            "provider label error: middle / root".into(),
        ),
        (
            chain(&Decode::Codec(Layered)),
            "persistence codec error: middle / root".into(),
        ),
        (
            chain(&Decode::Facade(Layered)),
            "typed admission error: middle / root".into(),
        ),
    ] {
        assert_eq!(error, want);
    }
}
