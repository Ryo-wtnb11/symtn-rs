// Why not `forbid` in test builds: the unit tests install a counting global
// allocator, the one `unsafe` impl, behind a scoped `allow`.
#![cfg_attr(not(test), forbid(unsafe_code))]
#![cfg_attr(test, deny(unsafe_code))]

//! Structural vocabulary of symtn: spaces and sectors, fusion trees and their
//! keys, block structures and block views, and the structure caches.
//!
//! Lower-level crates may lower the block views to concrete strided kernels,
//! but no external strided or backend type is required to use this crate.

#[cfg(test)]
#[path = "../../tests/support/su2.rs"]
mod su2;
use core::fmt;
use core::ops::{Add, Mul};
use std::collections::{hash_map::Entry, BTreeMap};
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
#[cfg(test)]
use symtn_core as sector_types;
#[cfg(test)]
#[path = "../../tests/support/table_rules.rs"]
mod tables;

#[cfg(test)]
use num_complex::Complex64;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
pub use symtn_sectors::GenericFusion;
pub use symtn_sectors::{charge, object, spin, Anyon, Charge};
pub use symtn_sectors::{
    BraidingStyle, CU1Error, FusionCategory, FusionStyle, GroupError, GroupId, HalfIntError, Lie,
    LieError, LieGroup, LieIrrep, LieRuleError, U1Error, ZNError,
};
pub use symtn_sectors::{
    BraidingStyleKind, CU1Irrep, CanonicalUnitAdmission, CanonicalUnitFusionRule,
    CategoricalScalar, CategoryAdapterError, CategoryAdmissionError, CategoryCodec,
    CategoryFailure, CategoryOperation, CategoryProvider, CategoryRule,
    CheckedCanonicalUnitFusionRule, CheckedFusionAlgebra, CheckedGenericFusion,
    CheckedGenericPivotal, CheckedGenericRigidSymbols, CoupledSectorFold, CoupledSectorFoldBuilder,
    EnumeratedCodec, FermionParity, FermionParityIrrep, FusionAlgebraError, FusionRule,
    FusionStyleKind, GenericFArray, GenericRMatrix, HalfInt, InfallibleGeneric, IntoSector,
    MultiplicityFreeFusion, MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols,
    MultiplicityFreeRigidSymbols, PhysicalBasisError, PhysicalFusionBasis, Product,
    ProductAdmission, ProductRuleError, ProductSector, ProductSectorCodec, ProductSectorCodecError,
    ProductSectorComponent, RuleIdentity, SectorCodec, SectorId, SectorOrderKey, SectorVec,
    SymbolShapeError, TableCategory, TableError, TableObject, TensorKitProductCodec, Trivial,
    TrivialIrrep, TypedSectorAdmission, U1Irrep, UncertifiedUnitAdmission, ZNIrrep, CU1, U1, ZN,
};
#[cfg(any(test, feature = "testing"))]
pub use symtn_sectors::{GenericFusionSymbols, GenericRigidSymbols};
pub use symtn_sectors::{PersistedRule, PersistedRuleError};

pub mod axes;
mod storage;
pub use storage::*;
mod sector;
pub use sector::*;
mod fusion_space;
pub use fusion_space::*;
mod fusion_tree;
pub use fusion_tree::*;
mod block_structure;
pub use block_structure::*;
mod cache;
#[doc(hidden)]
pub use cache::{
    register_structure_cache, set_structure_cache_byte_budget, structure_cache_info,
    structure_cache_infos, ErasedStructureCacheControl, StructureCache,
    StructureCacheRegistrationError,
};
pub use cache::{StructureCacheInfo, StructureCacheKind};
/// Borrowed-key lookups into a [`StructureCache`] implement this.
#[doc(hidden)]
pub use quick_cache::Equivalent as StructureCacheEquivalent;
mod block_view;
pub use block_view::*;
mod error;
pub use error::*;
#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod testing;

#[cfg(test)]
#[path = "../../tests/support/isolation.rs"]
mod isolation;
#[cfg(test)]
mod probe;
#[cfg(test)]
#[path = "../../tests/support/product_codec.rs"]
mod product_codec;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::test_support;
