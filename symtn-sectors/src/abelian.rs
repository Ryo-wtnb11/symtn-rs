//! U(1) and the trivial (no-symmetry) rule as symtn fusion rules.
//!
//! The rule is the fusion-symbols category `U1` behind the shared category
//! adapter, which supplies every symbol (dual, fusion, N, F, R, A, B, dims,
//! twist, Frobenius–Schur phase) in TensorKitSectors 0.3.9's conventions.
//! The label is fusion-symbols' `U1Irrep`; this module owns only its
//! `SectorId` codec, TensorKit order keys, identity, and checked error
//! contract. An inadmissible F or R is `0.0`, as in TensorKitSectors. A `SectorId`
//! outside the rule's domain panics in the infallible symbols, as in the
//! other providers.
//!
//! The trivial rule is `ZN::new(1)` under the enumerated codec with a
//! symtn-owned label, [`TrivialIrrep`]. Why not `ZNIrrep::new(0, 1)` as the
//! label: fusion-symbols has no category named for the trivial group, and a
//! user writing a tensor without symmetry should not name a cyclic group.

use std::{convert::Infallible, sync::LazyLock};

use fusion_symbols::{
    category::{FusionCategory, GroupRepresentations},
    finite::{ZNIrrep, ZN},
    lie::{U1Error, U1Irrep, U1},
};

use crate::category_rule::{
    admit_in_order, fusion_algebra_error, AdapterAccess, CanonicalUnitAdmission,
    CategoryAdapterError, CategoryCodec, CategoryFailure, CategoryOperation,
};
use crate::{
    CheckedFusionAlgebra, EnumeratedCodec, FusionAlgebraError, MultiplicityFreeAdmissionMode,
    PhysicalBasisError, PhysicalFusionBasis, RuleIdentity, SectorId, SectorOrderKey,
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
    type Error = PhysicalBasisError<Infallible>;

    fn try_carrier_dimension(&self, sector: SectorId) -> Result<usize, Self::Error> {
        one_dimensional_carrier(self, sector)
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
        one_dimensional_fusion_element(
            self,
            [left, right, coupled],
            [left_basis, right_basis, coupled_basis],
            multiplicity,
        )
    }
}

/// TensorKit's `Trivial`: tensors without symmetry, whose spaces are `ℂ^n`.
///
/// The one sector is [`TrivialIrrep`], id `0`, self-dual, and every symbol
/// is `1`, so a tensor is one dense block, column-major over its codomain
/// then domain legs. A space's dual is a distinct space, as for TensorKit's
/// `ComplexSpace`. The rule is fusion-symbols' `ZN::new(1)` (Rep(Z_1),
/// which TensorKitSectors names as equivalent to `Trivial`) under a codec
/// whose label is [`TrivialIrrep`].
///
/// ```
/// use symtn_sectors::{SectorCodec, SectorId, TrivialFusionRule, TrivialIrrep};
///
/// let rule = TrivialFusionRule::new();
/// assert_eq!(rule.encode_sector(&TrivialIrrep), Ok(SectorId::new(0)));
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TrivialFusionRule {
    category: ZN,
}

/// The one sector of [`TrivialFusionRule`], TensorKit's `Trivial()`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TrivialIrrep;

impl TrivialFusionRule {
    pub fn new() -> Self {
        Self {
            category: ZN::new(1).expect("1 is a nonzero modulus"),
        }
    }
}

impl Default for TrivialFusionRule {
    fn default() -> Self {
        Self::new()
    }
}

impl From<TrivialIrrep> for SectorId {
    fn from(_: TrivialIrrep) -> Self {
        Self::new(0)
    }
}

static TRIVIAL_IDENTITY: LazyLock<RuleIdentity> =
    LazyLock::new(RuleIdentity::of_type::<TrivialFusionRule>);

/// `ZN::new(1)`'s enumerated codec with the label renamed to [`TrivialIrrep`].
#[derive(Debug)]
pub struct TrivialCodec;

type ZnCodec = EnumeratedCodec<MultiplicityFreeAdmissionMode>;

impl CategoryCodec<ZN> for TrivialCodec {
    type Sector = TrivialIrrep;
    type Error = FusionAlgebraError;
    type Mode = MultiplicityFreeAdmissionMode;
    type Unit = CanonicalUnitAdmission;

    fn encode_label<'a>(
        &self,
        _category: impl Fn() -> &'a ZN + Copy,
        _rule: &RuleIdentity,
        label: &TrivialIrrep,
    ) -> Result<SectorId, FusionAlgebraError> {
        Ok(SectorId::from(*label))
    }

    fn decode_label<'a>(
        &self,
        category: impl Fn() -> &'a ZN + Copy,
        id: SectorId,
    ) -> Result<TrivialIrrep, FusionAlgebraError> {
        self.object(category, id).map(|_| TrivialIrrep)
    }

    fn object<'a>(
        &self,
        category: impl Fn() -> &'a ZN + Copy,
        id: SectorId,
    ) -> Result<ZNIrrep, FusionAlgebraError> {
        ZnCodec::new().object(category, id)
    }

    fn sector_id<'a>(
        &self,
        category: impl Fn() -> &'a ZN + Copy,
        rule: &RuleIdentity,
        object: &ZNIrrep,
    ) -> Result<SectorId, FusionAlgebraError> {
        ZnCodec::new().sector_id(category, rule, object)
    }

    fn map_error(
        &self,
        inputs: &[SectorId],
        error: CategoryAdapterError<Infallible>,
    ) -> FusionAlgebraError {
        CategoryCodec::<ZN>::map_error(&ZnCodec::new(), inputs, error)
    }
}

impl crate::seal::Provider for TrivialFusionRule {}

crate::category_rule::multiplicity_free_adapter_impls!(TrivialFusionRule, TrivialIrrep, f64);

impl AdapterAccess for TrivialFusionRule {
    type Category = ZN;
    type Codec = TrivialCodec;

    fn category(&self) -> &ZN {
        &self.category
    }
    fn codec(&self) -> &TrivialCodec {
        &TrivialCodec
    }
    fn identity(&self) -> &RuleIdentity {
        &TRIVIAL_IDENTITY
    }
    fn vacuum_id(&self) -> SectorId {
        SectorId::from(TrivialIrrep)
    }
}

impl PhysicalFusionBasis for TrivialFusionRule {
    type Scalar = f64;
    type Error = PhysicalBasisError<Infallible>;

    fn try_carrier_dimension(&self, sector: SectorId) -> Result<usize, Self::Error> {
        one_dimensional_carrier(self, sector)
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
        one_dimensional_fusion_element(
            self,
            [left, right, coupled],
            [left_basis, right_basis, coupled_basis],
            multiplicity,
        )
    }
}

/// The carrier dimension, `1`, of a valid sector of a rule whose irreps are
/// all one-dimensional.
fn one_dimensional_carrier<R>(
    rule: &R,
    sector: SectorId,
) -> Result<usize, PhysicalBasisError<Infallible>>
where
    R: AdapterAccess,
    R::Codec: CategoryCodec<R::Category, Error = FusionAlgebraError>,
{
    rule.codec().object(|| rule.category(), sector)?;
    Ok(1)
}

/// One fusion-tensor element of a rule whose irreps are all one-dimensional:
/// the only basis index is `0`, and the element is the category's CGC.
fn one_dimensional_fusion_element<R>(
    rule: &R,
    sectors: [SectorId; 3],
    bases: [usize; 3],
    multiplicity: usize,
) -> Result<f64, PhysicalBasisError<Infallible>>
where
    R: AdapterAccess + CheckedFusionAlgebra,
    R::Codec: CategoryCodec<R::Category, Error = FusionAlgebraError>,
    R::Category: GroupRepresentations<Cgc = f64>,
{
    let [left, right, coupled] = sectors;
    let fusion_multiplicity = rule.try_nsymbol(left, right, coupled)?;
    if multiplicity >= fusion_multiplicity {
        return Err(PhysicalBasisError::FusionMultiplicityOutOfBounds {
            left,
            right,
            coupled,
            multiplicity,
            dimension: fusion_multiplicity,
        });
    }
    for (sector, index) in sectors.into_iter().zip(bases) {
        if index != 0 {
            return Err(PhysicalBasisError::CarrierIndexOutOfBounds {
                sector,
                index,
                dimension: 1,
            });
        }
    }
    let object = |sector| rule.codec().object(|| rule.category(), sector);
    let (left, right, coupled) = (object(left)?, object(right)?, object(coupled)?);
    rule.category()
        .cgc(&left, &right, &coupled)
        .map_err(|error| {
            PhysicalBasisError::FusionAlgebra(FusionAlgebraError::CategoryFailure(
                CategoryFailure::new(error),
            ))
        })
}

#[cfg(test)]
mod tests;
