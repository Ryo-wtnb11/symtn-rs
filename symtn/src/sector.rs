//! Symmetry contract: everything a user needs to add a symmetry or to bound
//! generic tensor code by one.
//!
//! A category defined outside this workspace is a `fusion_symbols` category;
//! [`CategoryRule`] with an [`EnumeratedCodec`] (or a [`CategoryCodec`] of
//! its own) makes it a provider that uses the same
//! [`crate::typed::TensorMap`] API as the built-in rules ([`U1FusionRule`],
//! [`LieGroupFusionRule`], ...) exported here. [`TrivialFusionRule`] is the
//! rule of tensors without symmetry (TensorKit's `Trivial`, spaces `ℂ^n`). The provider traits are sealed
//! bounds, not an extension point. This module is the only path to each item
//! it lists.
//!
//! A category's labels pass through the adapter into spaces and tensors:
//!
//! ```
//! use symtn::sector::{
//!     CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, SectorCodec, SectorId,
//!     TableCategory,
//! };
//! use symtn::typed::{Complex64, GradedSpace, Runtime, TensorMap};
//!
//! # fn main() -> Result<(), symtn::typed::Error> {
//! let engine = &mut symtn::typed::CpuEngine::serial();
//! let category = TableCategory::fibonacci();
//! let rule = CategoryRule::try_new(
//!     category,
//!     EnumeratedCodec::<MultiplicityFreeAdmissionMode>::new(),
//! )?;
//! // Ids enumerate the table's objects: 0 is the unit, 1 is τ.
//! let tau = rule.decode_sector(SectorId::new(1))?;
//! let v = GradedSpace::new(rule, [(tau, 2)])?;
//! let runtime = Runtime::new();
//! let tensor: TensorMap<_, Complex64> = TensorMap::zeros(engine, &runtime, [&v], [&v])?;
//! assert_eq!(tensor.subblock_count(), 1);
//! # Ok(())
//! # }
//! ```

/// Values the space and tensor entries accept as sector labels.
pub use symtn_core::{charge, spin, Charge, IntoSector};
pub use symtn_core::{
    BraidingStyleKind, FusionStyleKind, GenericFArray, GenericRMatrix, RuleIdentity,
    SectorOrderKey, SectorVec,
};
/// The errors of the label and group constructors above.
pub use symtn_core::{CU1Error, GroupError, HalfIntError, LieError, U1Error, ZNError};
/// Built-in fusion rules, their sector labels, and product constructors.
pub use symtn_core::{
    CU1FusionRule, CU1Irrep, FermionParityFusionRule, FermionParityIrrep, HalfInt,
    ProductAdmission, ProductFusionRule, ProductFusionRuleError, ProductSector, SectorId,
    TableCategory, TableError, TableObject, TrivialFusionRule, TrivialIrrep, U1FusionRule, U1Irrep,
    ZNFusionRule, ZNIrrep,
};
/// The fusion rule of a `fusion_symbols` category: the extension point for a
/// category defined outside symtn, with its codec and admission vocabulary.
pub use symtn_core::{
    CanonicalUnitAdmission, CategoryAdapterError, CategoryAdmissionError, CategoryCodec,
    CategoryFailure, CategoryOperation, CategoryProvider, CategoryRule, EnumeratedCodec,
    UncertifiedUnitAdmission,
};
/// Rule traits: the sealed fusion, symbol and admission interfaces of every
/// provider, and the bounds generic code names.
pub use symtn_core::{
    CanonicalUnitFusionRule, CategoricalScalar, CheckedCanonicalUnitFusionRule,
    CheckedFusionAlgebra, CheckedGenericFusion, CheckedGenericPivotal, CheckedGenericRigidSymbols,
    CoupledSectorFold, FusionRule, MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols,
    MultiplicityFreeRigidSymbols, PhysicalFusionBasis, SectorCodec, TypedSectorAdmission,
};
/// Sealed admission modes: the values of `TypedSectorAdmission::Mode`.
pub use symtn_core::{CheckedGenericAdmissionMode, MultiplicityFreeAdmissionMode};
pub use symtn_core::{GroupId, LieGroupFusionRule, LieGroupFusionRuleError, LieIrrep};
/// Vocabulary the rule traits' signatures use.
pub use symtn_core::{PhysicalBasisError, ProductSectorComponent, SymbolShapeError};
/// Label codecs of a [`ProductFusionRule`], its third type parameter.
pub use symtn_core::{ProductSectorCodec, ProductSectorCodecError, TensorKitProductCodec};
