use super::*;
use crate::fusion_tree::CheckedGenericSymbolError;
use crate::{CategoryFailure, ProductRuleError};
use wrapped::{chain, Layered};

#[path = "../../../tests/support/error_chain.rs"]
mod wrapped;

// What: a wrapper prints its cause once and its `source` continues below it.
#[test]
fn wrappers_print_each_message_once() {
    type Structure = CheckedGenericStructureError<Layered>;
    type Symbol = CheckedGenericSymbolError<Layered>;

    let core = CoreError::DimensionMismatch {
        expected: 1,
        actual: 2,
    };
    let algebra = FusionAlgebraError::CategoryFailure(CategoryFailure::new(Layered));
    for (error, want) in [
        (
            chain(&CheckedFusionSpaceError::from(core.clone())),
            core.to_string(),
        ),
        (
            chain(&CheckedFusionSpaceError::from(algebra)),
            "fusion category failed: middle / root".into(),
        ),
        (chain(&Structure::Core(core.clone())), core.to_string()),
        (chain(&Structure::Provider(Layered)), "middle / root".into()),
        // However many wrappers hold a category's error, it is named once.
        (
            chain(&CheckedGenericStructureError::Provider(ProductRuleError::<
                _,
                Layered,
            >::Left(
                FusionAlgebraError::CategoryFailure(CategoryFailure::new(Layered)),
            ))),
            "the left factor rejected its component: fusion category failed: middle / root".into(),
        ),
        (chain(&Symbol::Core(core.clone())), core.to_string()),
        (chain(&Symbol::Provider(Layered)), "middle / root".into()),
    ] {
        assert_eq!(error, want);
    }
}
