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
//! use symtn::typed::{Complex64, GradedSpace, TensorMap};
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
//! let tensor: TensorMap<_, Complex64> = TensorMap::zeros(engine, [&v], [&v])?;
//! assert_eq!(tensor.subblock_count(), 1);
//! # Ok(())
//! # }
//! ```
//!
//! # Product symmetries
//!
//! A product of rules is a rule: build it with [`ProductFusionRule::new`] and
//! write its labels as pairs (stored as [`ProductSector`]). `fZ2 ⊠ U(1)`, or
//! any other ordered product of admitted components, then goes through the
//! same [`GradedSpace::new`](crate::typed::GradedSpace::new) and
//! [`TensorMap::zeros`](crate::typed::TensorMap::zeros) as a single symmetry:
//!
//! ```
//! use symtn::sector::{charge, FermionParityFusionRule, FermionParityIrrep};
//! use symtn::sector::{ProductFusionRule, U1FusionRule};
//! use symtn::typed::{Error, GradedSpace, TensorMap};
//!
//! # fn main() -> Result<(), Error> {
//! let engine = &mut symtn::typed::CpuEngine::serial();
//! let rule = ProductFusionRule::new(FermionParityFusionRule, U1FusionRule)?;
//!
//! let even = (FermionParityIrrep::EVEN, charge(0));
//! let odd = (FermionParityIrrep::ODD, charge(1));
//! let v = GradedSpace::new(rule, [(even, 2), (odd, 1)])?;
//! assert_eq!(v.degeneracy(even)?, 2);
//!
//! let t: TensorMap<_, f64> = TensorMap::zeros(engine, [&v], [&v])?;
//! assert_eq!(t.subblock_count(), 2);
//! # Ok(())
//! # }
//! ```
//!
//! Three or more factors are the same call again, because the product is
//! itself a provider. The spelling
//!
//! ```text
//! ProductFusionRule::new(ProductFusionRule::new(FermionParityFusionRule, U1FusionRule)?, LieGroupFusionRule::multiplicity_free(GroupId::su(2)?)?)?
//! ```
//!
//! is the left-associated `(fZ2 ⊠ U(1)) ⊠ SU(2)`, whose labels are
//! `ProductSector::new(ProductSector::new(parity, charge), spin)` — the label nests in
//! step with the provider. **Factor order and association are structure, not
//! an equivalence.** `U(1) ⊠ fZ2` and `fZ2 ⊠ U(1)` are both legal, are
//! different Rust types with different [`RuleIdentity`]s, and
//! converting between them is an explicit component swap; nothing permutes
//! factors for you. Association is where symtn diverges from TensorKit rather
//! than mirrors it: TK's `⊠` flattens nested products into one
//! `ProductSector{Tuple{…}}`, so association is unobservable there, while
//! symtn keeps the nesting in the Rust type — see
//! [`ProductFusionRule`] for the full statement.
//!
//! The product-provider claim is subject to the capability bounds of the
//! operation being called. Host paths admit complex categorical scalars where
//! the corresponding categorical-scalar and recoupling bounds are present;
//! some decompositions, network paths, and CUDA remain narrower.
//!
//! **`ProductSector` is not `ProductSpace`.** [`ProductSector`] is
//! a *sector label*: one irrep of a Deligne product category, TensorKit's
//! `ProductSector` (from `TensorKitSectors`).
//! TensorKit's `ProductSpace` is the unrelated leg-level notion — an ordered
//! list of vector spaces forming a tensor's codomain or domain — which symtn
//! spells as the `[&v, &w]` leg slices passed to every constructor, not
//! as a public container type.

/// Values the space and tensor entries accept as sector labels.
pub use symtn_core::{charge, spin, Charge, IntoSector};
/// The `fusion_symbols` side of a [`CategoryRule`]: the category trait, the
/// styles it reports, and the group a [`GroupId`] resolves to.
pub use symtn_core::{BraidingStyle, FusionCategory, FusionStyle, LieGroup};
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
/// The built-in rules a snapshot stores by name, and the error of rebuilding
/// one ([`crate::TensorMap::from_bytes`]).
pub use symtn_core::{PersistedRule, PersistedRuleError};
/// Vocabulary the rule traits' signatures use.
pub use symtn_core::{PhysicalBasisError, ProductSectorComponent, SymbolShapeError};
/// Label codecs of a [`ProductFusionRule`], its third type parameter.
pub use symtn_core::{ProductSectorCodec, ProductSectorCodecError, TensorKitProductCodec};
