//! Symmetry contract: everything a user needs to add a symmetry or to bound
//! generic tensor code by one.
//!
//! A category defined outside this workspace is a `fusion_symbols` category;
//! [`CategoryRule`] with an [`EnumeratedCodec`] (or a [`CategoryCodec`] of
//! its own) makes it a provider that uses the same
//! [`Tensor`](crate::Tensor) API as the built-in rules ([`U1`],
//! [`Lie`], ...) exported here. [`Trivial`] is the
//! rule of tensors without symmetry, as in TensorKit (spaces `ℂ^n`). The provider traits are sealed
//! bounds, not an extension point. This module is the only path to each item
//! it lists.
//!
//! SU(2) is [`Lie::su2`] and SU(N) for `N >= 3` is [`Lie::su`].
//! [`Lie::multiplicity_free`] and [`Lie::generic`] take the [`GroupId`] of
//! any group.
//!
//! `fusion_symbols` has categories of the same names as some rules here:
//! `lie::U1`, `lie::CU1`, `finite::ZN`, `fermion::FermionParity` and
//! `product::Product`. A rule adds sector ids, an identity and checked errors
//! to its category, and only a rule goes into a
//! [`GradedSpace`](crate::GradedSpace). Code that uses both crates names the
//! category by its module, as `finite::ZN::new(3)`.
//!
//! A category's labels pass through the adapter into spaces and tensors:
//!
//! ```
//! use symtn::sector::{
//!     CategoryRule, EnumeratedCodec, MultiplicityFreeFusion, SectorCodec, SectorId,
//!     TableCategory,
//! };
//! use symtn::{Complex64, GradedSpace, Tensor};
//!
//! # fn main() -> Result<(), symtn::Error> {
//! let engine = &mut symtn::CpuEngine::serial();
//! let category = TableCategory::fibonacci();
//! let rule = CategoryRule::try_new(
//!     category,
//!     EnumeratedCodec::<MultiplicityFreeFusion>::new(),
//! )?;
//! // Ids enumerate the table's objects: 0 is the unit, 1 is τ.
//! let tau = rule.decode_sector(SectorId::new(1))?;
//! let v = GradedSpace::new(rule, [(tau, 2)])?;
//! let tensor: Tensor<_, Complex64> = Tensor::zeros(engine, [&v], [&v])?;
//! assert_eq!(tensor.subblock_count(), 1);
//! # Ok(())
//! # }
//! ```
//!
//! # Writing and reading labels
//!
//! Every label argument takes the short written form ([`IntoSector`]); a label
//! that symtn returns is the stored type, read by its methods:
//!
//! | Rule | Write | Stored label | Read |
//! |---|---|---|---|
//! | [`U1`] | `charge(-1)` | [`U1Irrep`] | `label.charge()`, an `i32` |
//! | [`ZN`] | `charge(1)` | [`ZNIrrep`] | `label.charge()`, a `u32` below N |
//! | [`Lie::su2`] | `spin(1) / 2` | [`LieIrrep`] | `label.spin()`, an `Option<HalfInt>` |
//! | [`Product`] | `(charge(1), spin(1) / 2)` | [`ProductSector`] | `label.left()`, `label.right()` |
//!
//! To compare a stored label with a written one, turn the written one into a
//! label of the rule with [`IntoSector::into_sector`]:
//!
//! ```
//! use symtn::sector::{charge, spin, IntoSector, Lie, Product, U1};
//! use symtn::GradedSpace;
//!
//! # fn main() -> Result<(), symtn::Error> {
//! let rule = Product::new(U1, Lie::su2())?;
//! let wanted = (charge(1), spin(1) / 2).into_sector(&rule)?;
//! let v = GradedSpace::new(rule, [((charge(1), spin(1) / 2), 3)])?;
//! let label = &v.sectors()?[0];
//! assert_eq!(label.left().charge(), 1);
//! assert_eq!(label.right().spin(), Some(spin(1) / 2));
//! assert_eq!(*label, wanted);
//! # Ok(())
//! # }
//! ```
//!
//! # Product symmetries
//!
//! A product of rules is a rule: build it with [`Product::new`] and
//! write its labels as pairs (stored as [`ProductSector`]). `fZ2 ⊠ U(1)`, or
//! any other ordered product of admitted components, then goes through the
//! same [`GradedSpace::new`](crate::GradedSpace::new) and
//! [`Tensor::zeros`](crate::Tensor::zeros) as a single symmetry:
//!
//! ```
//! use symtn::sector::{
//!     charge, FermionParity, FermionParityIrrep, Product, U1,
//! };
//! use symtn::{Error, GradedSpace, Tensor};
//!
//! # fn main() -> Result<(), Error> {
//! let engine = &mut symtn::CpuEngine::serial();
//! let rule = Product::new(FermionParity, U1)?;
//!
//! let even = (FermionParityIrrep::EVEN, charge(0));
//! let odd = (FermionParityIrrep::ODD, charge(1));
//! let v = GradedSpace::new(rule, [(even, 2), (odd, 1)])?;
//! assert_eq!(v.degeneracy(even)?, 2);
//!
//! let t: Tensor<_, f64> = Tensor::zeros(engine, [&v], [&v])?;
//! assert_eq!(t.subblock_count(), 2);
//! # Ok(())
//! # }
//! ```
//!
//! Three or more factors are the same call again, because the product is
//! itself a provider. The spelling
//!
//! ```text
//! Product::new(Product::new(FermionParity, U1)?, Lie::su2())?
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
//! [`Product`] for the full statement.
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

// Values the space and tensor entries accept as sector labels.
pub use symtn_core::{charge, spin, Charge, IntoSector};
// The `fusion_symbols` side of a `CategoryRule`: the category trait, the
// styles it reports, and the group a `GroupId` resolves to.
pub use symtn_core::{BraidingStyle, FusionCategory, FusionStyle, LieGroup};
pub use symtn_core::{
    BraidingStyleKind, FusionStyleKind, GenericFArray, GenericRMatrix, RuleIdentity,
    SectorOrderKey, SectorVec,
};
// The errors of the label and group constructors above.
pub use symtn_core::{CU1Error, GroupError, HalfIntError, LieError, U1Error, ZNError};
// Built-in fusion rules, their sector labels, and product constructors.
pub use symtn_core::{
    CU1Irrep, FermionParity, FermionParityIrrep, HalfInt, Product, ProductAdmission,
    ProductRuleError, ProductSector, SectorId, TableCategory, TableError, TableObject, Trivial,
    TrivialIrrep, U1Irrep, ZNIrrep, CU1, U1, ZN,
};
// The fusion rule of a `fusion_symbols` category: the extension point for a
// category defined outside symtn, with its codec and admission vocabulary.
pub use symtn_core::{
    CanonicalUnitAdmission, CategoryAdapterError, CategoryAdmissionError, CategoryCodec,
    CategoryFailure, CategoryOperation, CategoryProvider, CategoryRule, EnumeratedCodec,
    UncertifiedUnitAdmission,
};
// Rule traits: the sealed fusion, symbol and admission interfaces of every
// provider, and the bounds generic code names.
pub use symtn_core::{
    CanonicalUnitFusionRule, CategoricalScalar, CheckedCanonicalUnitFusionRule,
    CheckedFusionAlgebra, CheckedGenericFusion, CheckedGenericPivotal, CheckedGenericRigidSymbols,
    CoupledSectorFold, FusionRule, MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols,
    MultiplicityFreeRigidSymbols, PhysicalFusionBasis, SectorCodec, TypedSectorAdmission,
};
// Sealed admission modes: the values of `TypedSectorAdmission::Mode`.
pub use symtn_core::{GenericFusion, MultiplicityFreeFusion};
pub use symtn_core::{GroupId, Lie, LieIrrep, LieRuleError};
// The built-in rules a snapshot stores by name, and the error of rebuilding
// one (`Tensor::from_bytes`).
pub use symtn_core::{PersistedRule, PersistedRuleError};
// Vocabulary the rule traits' signatures use.
pub use symtn_core::{PhysicalBasisError, ProductSectorComponent, SymbolShapeError};
// Label codecs of a `Product`, its third type parameter.
pub use symtn_core::{ProductSectorCodec, ProductSectorCodecError, TensorKitProductCodec};
