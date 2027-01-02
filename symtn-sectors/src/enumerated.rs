//! Z_N, fermion parity and CU(1): fusion-symbols categories under the
//! enumerated codec.
//!
//! Each rule is the fusion-symbols category under multiplicity-free
//! [`EnumeratedCodec`] admission: Z_N a [`CategoryRule`], which carries its
//! modulus, and the data-less fermion parity and CU(1) unit structs. The category supplies
//! every symbol in TensorKitSectors 0.3.9's conventions, the public labels
//! are the category's own objects, and a `SectorId` is the object's frozen
//! enumeration index: the charge for Z_N, `0` even and `1` odd for fermion
//! parity, and `0+`, `0-`, then `2j + 1` for CU(1).

use std::sync::LazyLock;

use fusion_symbols::{
    fermion::{self, FermionParityIrrep},
    finite::{self, ZNIrrep},
    lie::{self, CU1Irrep},
    table::TableCategory,
};

use crate::category_rule::AdapterAccess;
use crate::{
    CategoryRule, EnumeratedCodec, FusionAlgebraError, MultiplicityFreeFusion, RuleIdentity,
    SectorId,
};

type Enumerated = EnumeratedCodec<MultiplicityFreeFusion>;

/// TensorKit's `ZNIrrep{N}` fusion rule; `Z2Irrep` is `N = 2`.
///
/// Labels are fusion-symbols' [`ZNIrrep`], built with
/// `ZNIrrep::new(charge, modulus)`; the modulus is the category's.
///
/// ```
/// use symtn_sectors::{SectorCodec, SectorId, ZN, ZNIrrep};
///
/// let z3 = ZN::new(3).unwrap();
/// let modulus = z3.category().modulus();
/// let two = ZNIrrep::new(-1, modulus).unwrap();
/// assert_eq!(z3.encode_sector(&two), Ok(SectorId::new(2)));
/// ```
pub type ZN = CategoryRule<finite::ZN, Enumerated>;

/// The fusion rule of an AnyonWiki table, built for Fibonacci and Ising by
/// [`Anyon::fibonacci`] and [`Anyon::ising`]: TensorKit's `FibonacciAnyon` and
/// `IsingAnyon`.
///
/// Both categories have this one type, so a signature reads
/// `GradedSpace<Anyon>`; the rule identity tells them apart. The stored label
/// is fusion-symbols' [`TableObject`](crate::TableObject), written
/// [`object(index)`](crate::object).
///
/// ```
/// use symtn_sectors::{object, Anyon, FusionRule, IntoSector, SectorCodec};
///
/// let fibonacci = Anyon::fibonacci();
/// let tau = object(1).into_sector(&fibonacci).unwrap();
/// let tau = fibonacci.encode_sector(&tau).unwrap();
/// // tau x tau = 1 + tau
/// assert_eq!(fibonacci.fusion_channels(tau, tau).len(), 2);
/// assert!(object(2).into_sector(&fibonacci).is_err());
/// ```
pub type Anyon = CategoryRule<TableCategory, Enumerated>;

/// TensorKit's `FermionParity` fusion rule.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct FermionParity;

/// TensorKit's `CU1Irrep` fusion rule.
///
/// A fusion whose channel leaves fusion-symbols' `u32` twice-charge range is
/// `FusionNotRepresentable`. `N` is the category's exact value even there,
/// as TensorKit's `Nsymbol` is: it compares charges and never builds the
/// unrepresentable channel.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct CU1;

/// A data-less rule over a unit-struct category under the enumerated codec.
macro_rules! unit_enumerated_rule {
    ($rule:ident, $category:path, $sector:ty) => {
        const _: () = {
            static IDENTITY: LazyLock<RuleIdentity> = LazyLock::new(RuleIdentity::of_type::<$rule>);
            const CODEC: Enumerated = EnumeratedCodec::new();

            impl crate::seal::Provider for $rule {}

            crate::category_rule::multiplicity_free_adapter_impls!($rule, $sector, f64);

            impl AdapterAccess for $rule {
                type Category = $category;
                type Codec = Enumerated;

                fn category(&self) -> &$category {
                    &$category
                }
                fn codec(&self) -> &Enumerated {
                    &CODEC
                }
                fn identity(&self) -> &RuleIdentity {
                    &IDENTITY
                }
                // The enumerated codec numbers the canonical unit `0`.
                fn vacuum_id(&self) -> SectorId {
                    SectorId::new(0)
                }
            }
        };
    };
}

unit_enumerated_rule!(FermionParity, fermion::FermionParity, FermionParityIrrep);
unit_enumerated_rule!(CU1, lie::CU1, CU1Irrep);

impl ZN {
    /// The Z_N rule of `modulus`.
    ///
    /// # Errors
    ///
    /// `UnrepresentableSectorLabel` for a zero modulus.
    pub fn new(modulus: u32) -> Result<Self, FusionAlgebraError> {
        let category = finite::ZN::new(modulus).map_err(|_| {
            FusionAlgebraError::UnrepresentableSectorLabel {
                rule: RuleIdentity::of_type::<Self>(),
                label: "Z_N modulus must be nonzero".into(),
            }
        })?;
        // Z_N is multiplicity-free, has a known braiding style and a
        // canonical unit at enumeration index 0, so the codec admits it.
        Ok(CategoryRule::try_new(category, EnumeratedCodec::new())
            .expect("Z_N is admitted by the enumerated codec"))
    }
}

impl Anyon {
    /// Fibonacci anyons: `object(0)` is the unit, `object(1)` is `τ`.
    ///
    /// Each call reads the table again; clone the rule, or share one `Arc`,
    /// to reuse it.
    pub fn fibonacci() -> Self {
        Self::shipped(TableCategory::fibonacci())
    }

    /// Ising anyons: `object(0)` is the unit, `object(1)` is the fermion `ψ`
    /// and `object(2)` is `σ`. TensorKit's `IsingAnyon` lists `σ` before `ψ`.
    ///
    /// Each call reads the table again, as in [`Self::fibonacci`].
    pub fn ising() -> Self {
        Self::shipped(TableCategory::ising())
    }

    fn shipped(category: TableCategory) -> Self {
        // Both tables are multiplicity-free with an anyonic braiding and a
        // canonical unit at index 0, so the codec admits them.
        CategoryRule::try_new(category, EnumeratedCodec::new())
            .expect("the table is admitted by the enumerated codec")
    }
}

// Why no `From<CU1Irrep>`: the index `2j + 1` of the largest charges does
// not fit a 32-bit `usize`; encode CU(1) labels through the rule instead.

impl From<ZNIrrep> for SectorId {
    fn from(value: ZNIrrep) -> Self {
        Self::new(value.charge() as usize)
    }
}

impl From<FermionParityIrrep> for SectorId {
    fn from(value: FermionParityIrrep) -> Self {
        Self::new(usize::from(value.is_odd()))
    }
}

#[cfg(test)]
mod tests;
