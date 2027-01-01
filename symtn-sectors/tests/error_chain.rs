//! What: every wrapper error prints its cause once, with the context that
//! tells where it arose, and its `source` continues below the cause.

use fusion_symbols::lie::LieError;
use symtn_sectors::{
    CategoryAdapterError, CategoryAdmissionError, CategoryFailure, FusionAlgebraError, GroupId,
    LieRuleError, PhysicalBasisError, ProductRuleError, ProductSectorCodecError, SymbolShapeError,
};

use crate::wrapped::{chain, Layered};

#[test]
fn wrappers_print_each_message_once() {
    type Product = ProductRuleError<Layered, Layered>;
    type Adapter = CategoryAdapterError<Layered>;
    type Basis = PhysicalBasisError<Layered>;

    let failure = || CategoryFailure::new(Layered);
    let codec = ProductSectorCodecError::CodecRejected;
    let shape = SymbolShapeError {
        actual_len: 1,
        expected_len: Some(0),
    };
    let group = GroupId::su(0).unwrap_err();
    let allocation = Vec::<u8>::new().try_reserve(usize::MAX).unwrap_err();
    for (error, want) in [
        (
            chain(&Product::Left(Layered)),
            "the left factor rejected its component: middle / root".to_string(),
        ),
        (
            chain(&Product::Right(Layered)),
            "the right factor rejected its component: middle / root".into(),
        ),
        (
            chain(&Product::Codec(codec)),
            format!("the product sector id cannot be packed: {codec}"),
        ),
        (
            chain(&Product::Category(failure())),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&FusionAlgebraError::CategoryFailure(failure())),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&FusionAlgebraError::ProductCodec(codec)),
            codec.to_string(),
        ),
        (
            chain(&Basis::FusionAlgebra(FusionAlgebraError::CategoryFailure(
                failure(),
            ))),
            "fusion category failed: middle / root".into(),
        ),
        (
            chain(&Basis::Coefficient(Layered)),
            "basis coefficient provider failed: middle / root".into(),
        ),
        (
            chain(&CategoryAdmissionError::Codec(Layered)),
            "the category codec rejected the unit: middle / root".into(),
        ),
        (chain(&Adapter::Provider(Layered)), "middle / root".into()),
        (
            chain(&Adapter::MalformedSymbolData(shape)),
            format!("symbol storage disagrees with its fusion multiplicities: {shape}"),
        ),
        (
            chain(&LieRuleError::MalformedSymbolData(shape)),
            format!("malformed provider symbol data: {shape}"),
        ),
        (
            chain(&LieRuleError::Provider(LieError::LabelOverflow)),
            LieError::LabelOverflow.to_string(),
        ),
        (
            chain(&LieRuleError::LabelAllocation {
                len: 7,
                source: allocation.clone(),
            }),
            format!("could not allocate 7 label coordinates: {allocation}"),
        ),
        (
            chain(&LieRuleError::Group(group.clone())),
            group.to_string(),
        ),
    ] {
        assert_eq!(error, want);
    }
}
