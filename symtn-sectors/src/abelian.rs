//! U(1) as a symtn fusion rule.
//!
//! The rule is the fusion-symbols category `U1` behind the shared category
//! adapter, which supplies every symbol (dual, fusion, N, F, R, A, B, dims,
//! twist, Frobenius–Schur phase) in TensorKitSectors 0.3.9's conventions.
//! The label is fusion-symbols' `U1Irrep`; this module owns only its
//! `SectorId` codec, TensorKit order keys, identity, and checked error
//! contract. An inadmissible F or R is `0.0`, as in TensorKitSectors. A `SectorId`
//! outside the rule's domain panics in the infallible symbols, as in the
//! other providers.

use std::sync::LazyLock;

use fusion_symbols::{
    category::{FusionCategory, GroupRepresentations},
    lie::{U1Error, U1Irrep, U1},
};

use crate::category_rule::{
    admit_in_order, fusion_algebra_error, AdapterAccess, CanonicalUnitAdmission,
    CategoryAdapterError, CategoryCodec, CategoryFailure, CategoryOperation,
};
use crate::{
    CheckedFusionAlgebra, FusionAlgebraError, MultiplicityFreeAdmissionMode, PhysicalBasisError,
    PhysicalFusionBasis, RuleIdentity, SectorId, SectorOrderKey,
};

const fn u1_charge_to_zigzag_u32(charge: i32) -> u32 {
    ((charge as u32) << 1) ^ ((charge >> 31) as u32)
}

const fn u1_charge_from_zigzag_u32(encoded: u32) -> i32 {
    ((encoded >> 1) as i32) ^ -((encoded & 1) as i32)
}

/// The label of a U(1) zigzag id, `None` outside the label domain.
fn u1_irrep(sector: SectorId) -> Option<U1Irrep> {
    let encoded = u32::try_from(sector.id()).ok()?;
    U1Irrep::new(u1_charge_from_zigzag_u32(encoded)).ok()
}

fn checked_u1_irrep(sector: SectorId) -> Result<U1Irrep, FusionAlgebraError> {
    u1_irrep(sector).ok_or(FusionAlgebraError::InvalidSector { sector })
}

impl From<U1Irrep> for SectorId {
    fn from(value: U1Irrep) -> Self {
        Self::new(u1_charge_to_zigzag_u32(value.charge()) as usize)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct U1FusionRule;

static U1_IDENTITY: LazyLock<RuleIdentity> = LazyLock::new(RuleIdentity::of_type::<U1FusionRule>);

/// `U1Irrep` labels and zigzag ids over `U1`.
///
/// Why `N` also checks the fusion: symtn's checked algebra reports a sum
/// outside the label range as `FusionNotRepresentable` (stricter than
/// TensorKitSectors' `0`), so a caller that enumerates channels and one that
/// asks for `N` fail alike.
#[derive(Debug)]
pub struct U1Codec;

/// TensorKit `findindex - 1` of an integer U(1) charge, shared by
/// [`U1FusionRule`] and the Lie-group rule's torus charges; `None` past `u64`.
pub(crate) fn u1_order_position(charge: i64) -> Option<u64> {
    4u64.checked_mul(charge.unsigned_abs())
        .map(|position| position - u64::from(charge > 0))
}

impl CategoryCodec<U1> for U1Codec {
    type Sector = U1Irrep;
    type Error = FusionAlgebraError;
    type Mode = MultiplicityFreeAdmissionMode;
    type Unit = CanonicalUnitAdmission;

    fn encode_label<'a>(
        &self,
        _category: impl Fn() -> &'a U1 + Copy,
        _rule: &RuleIdentity,
        label: &U1Irrep,
    ) -> Result<SectorId, FusionAlgebraError> {
        Ok(SectorId::from(*label))
    }

    fn decode_label<'a>(
        &self,
        _category: impl Fn() -> &'a U1 + Copy,
        id: SectorId,
    ) -> Result<U1Irrep, FusionAlgebraError> {
        checked_u1_irrep(id)
    }

    fn object<'a>(
        &self,
        _category: impl Fn() -> &'a U1 + Copy,
        id: SectorId,
    ) -> Result<U1Irrep, FusionAlgebraError> {
        checked_u1_irrep(id)
    }

    fn sector_id<'a>(
        &self,
        _category: impl Fn() -> &'a U1 + Copy,
        _rule: &RuleIdentity,
        object: &U1Irrep,
    ) -> Result<SectorId, FusionAlgebraError> {
        Ok(SectorId::from(*object))
    }

    /// TensorKitSectors 0.3.9 `findindex(::SectorValues{U1Irrep}, c)`
    /// (`src/irreps/u1irrep.jl`) is `2|2q| + (2q <= 0)`: TensorKit also
    /// enumerates half-integer charges (0, 1/2, -1/2, 1, -1, ...), so an
    /// integer charge `q` sits at position `4q - 1` for `q > 0` and `4|q|`
    /// otherwise. The spacing matters inside a product's degree, not only the
    /// order.
    fn sector_order_key(&self, sector: SectorId) -> SectorOrderKey {
        let charge = match checked_u1_irrep(sector) {
            Ok(irrep) => irrep.charge(),
            Err(error) => panic!("{error}"),
        };
        SectorOrderKey::position(
            u1_order_position(i64::from(charge)).expect("an i32 charge's position fits u64"),
        )
    }

    fn admit<'a, const N: usize>(
        &self,
        category: impl Fn() -> &'a U1 + Copy,
        rule: &RuleIdentity,
        operation: CategoryOperation,
        ids: [SectorId; N],
    ) -> Result<[U1Irrep; N], FusionAlgebraError> {
        let objects = admit_in_order(self, category, rule, operation, ids)?;
        if let (CategoryOperation::N, [left, right, ..]) = (operation, objects.as_slice()) {
            if category().fusion(left, right).is_err() {
                return Err(FusionAlgebraError::FusionNotRepresentable {
                    left: ids[0],
                    right: ids[1],
                });
            }
        }
        Ok(objects)
    }

    fn map_error(
        &self,
        inputs: &[SectorId],
        error: CategoryAdapterError<U1Error>,
    ) -> FusionAlgebraError {
        // The only U(1) failure is a fusion leaving the charge range.
        if let (CategoryAdapterError::Provider(_), &[left, right]) = (&error, inputs) {
            if u1_irrep(left).is_some() && u1_irrep(right).is_some() {
                return FusionAlgebraError::FusionNotRepresentable { left, right };
            }
        }
        fusion_algebra_error(error)
    }
}

impl crate::seal::Provider for U1FusionRule {}

crate::category_rule::multiplicity_free_adapter_impls!(U1FusionRule, U1Irrep, f64);

impl AdapterAccess for U1FusionRule {
    type Category = U1;
    type Codec = U1Codec;

    fn category(&self) -> &U1 {
        &U1
    }
    fn codec(&self) -> &U1Codec {
        &U1Codec
    }
    fn identity(&self) -> &RuleIdentity {
        &U1_IDENTITY
    }
    fn vacuum_id(&self) -> SectorId {
        SectorId::from(U1.unit())
    }
}

impl PhysicalFusionBasis for U1FusionRule {
    type Scalar = f64;
    type Error = PhysicalBasisError<std::convert::Infallible>;

    fn try_carrier_dimension(&self, sector: SectorId) -> Result<usize, Self::Error> {
        checked_u1_irrep(sector)?;
        Ok(1)
    }

    fn try_fusion_tensor_element(
        &self,
        left: SectorId,
        right: SectorId,
        coupled: SectorId,
        left_basis: usize,
        right_basis: usize,
        coupled_basis: usize,
        multiplicity: usize,
    ) -> Result<Self::Scalar, Self::Error> {
        let fusion_multiplicity = self.try_nsymbol(left, right, coupled)?;
        if multiplicity >= fusion_multiplicity {
            return Err(PhysicalBasisError::FusionMultiplicityOutOfBounds {
                left,
                right,
                coupled,
                multiplicity,
                dimension: fusion_multiplicity,
            });
        }
        for (sector, index) in [
            (left, left_basis),
            (right, right_basis),
            (coupled, coupled_basis),
        ] {
            if index != 0 {
                return Err(PhysicalBasisError::CarrierIndexOutOfBounds {
                    sector,
                    index,
                    dimension: 1,
                });
            }
        }
        // `try_nsymbol` admitted all three labels.
        let [left, right, coupled] =
            [left, right, coupled].map(|sector| u1_irrep(sector).expect("admitted by try_nsymbol"));
        U1.cgc(&left, &right, &coupled).map_err(|error| {
            PhysicalBasisError::FusionAlgebra(FusionAlgebraError::CategoryFailure(
                CategoryFailure::new(error),
            ))
        })
    }
}

#[cfg(test)]
mod tests;
