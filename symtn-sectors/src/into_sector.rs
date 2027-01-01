//! Sector labels written as plain values and converted through the rule that
//! validates them.

use fusion_symbols::finite::ZNIrrep;
use fusion_symbols::lie::{CU1Irrep, HalfInt, U1Irrep};

use crate::{Anyon, FusionAlgebraError, SectorCodec, SectorId, TypedSectorAdmission, CU1, U1, ZN};

/// A value that names a sector label of rule `R`: TensorKit's
/// `convert(I, c)` in the `GradedSpace{I}` constructors.
///
/// Every rule accepts its own label, and each built-in rule accepts one plain
/// spelling of it, converted by the fusion-symbols constructor with whatever
/// the rule fixes (a modulus, a group):
///
/// | Rule | Accepted value |
/// |---|---|
/// | [`U1`] | [`charge(q)`](charge), `q` in the `i32` range |
/// | [`ZN`] | [`charge(q)`](charge), reduced modulo the rule's `N` |
/// | [`Lie`](crate::Lie) | `HalfInt` spin, written `spin(1) / 2` ([`spin`](crate::spin); SU(2), SO(3)); `[i64; N]` Dynkin labels; `([i64; N], [i64; K])` Dynkin labels and torus charges; `&LieIrrep` |
/// | [`CU1`] | `(HalfInt, u8)` |
/// | [`Anyon`] | [`object(index)`](object), the position in the category's table |
/// | [`Product`](crate::Product) | a pair `(x, y)` of values its factors accept, nesting |
///
/// A bare integer is not a label: in a `(label, degeneracy)` pair both
/// members would be anonymous integers, so an integer label is written as
/// the quantity it measures, `charge(0)`. A value the constructor rejects is
/// the rule's own label error, naming the value.
///
/// `M` only lets inference tell the impls apart; callers never name it, and
/// a bound on a rule's own label is `R::Sector: IntoSector<R>`.
///
/// ```
/// use symtn_sectors::{charge, IntoSector, U1, U1Irrep, ZN, ZNIrrep};
///
/// assert_eq!(charge(3).into_sector(&U1), Ok(U1Irrep::new(3).unwrap()));
/// let z3 = ZN::new(3).unwrap();
/// assert_eq!(charge(-1).into_sector(&z3), Ok(ZNIrrep::new(2, 3).unwrap()));
/// ```
// Why the marker parameter: Z_N's and CU(1)'s labels are
// `<C as fusion_symbols::FusionCategory>::Object`, a projection coherence
// cannot normalize (the trait and the category are upstream), so an `i64`
// impl beside an unmarked identity impl overlaps it (E0119).
pub trait IntoSector<R: TypedSectorAdmission, M = marker::Label> {
    /// The label this value names under `rule`.
    ///
    /// # Errors
    ///
    /// The rule's label error when the value names no label of `rule`.
    fn into_sector(self, rule: &R) -> Result<R::Sector, R::Error>;
}

/// Inference markers of [`IntoSector`]: which family of impls applies.
pub mod marker {
    /// The rule's own label.
    pub enum Label {}
    /// A plain value converted by a fusion-symbols constructor.
    pub enum Value {}
}

// Why no second identity impl for `&R::Sector`: it would need its own
// marker and would make a by-reference argument ambiguous, so by-reference
// input is given per label type that is not `Copy`.
impl<R: TypedSectorAdmission> IntoSector<R> for R::Sector {
    fn into_sector(self, _: &R) -> Result<R::Sector, R::Error> {
        Ok(self)
    }
}

/// The rule's label error for an input value it cannot convert.
pub(crate) fn unrepresentable(
    rule: &impl TypedSectorAdmission,
    input: impl core::fmt::Debug,
) -> FusionAlgebraError {
    FusionAlgebraError::UnrepresentableSectorLabel {
        rule: rule.typed_rule_identity(),
        label: format!("{input:?}"),
    }
}

/// An integer charge as written: a U(1) charge, or a Z_N charge taken
/// modulo the rule's `N`. Only the rule gives it meaning, so it is an
/// argument spelling, never a stored or returned label: spaces report
/// [`U1Irrep`] and [`ZNIrrep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Charge(i64);

/// The integer label `q` of a U(1) or Z_N rule, as in
/// `GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])`.
pub const fn charge(q: i64) -> Charge {
    Charge(q)
}

impl IntoSector<U1, marker::Value> for Charge {
    fn into_sector(self, rule: &U1) -> Result<U1Irrep, FusionAlgebraError> {
        i32::try_from(self.0)
            .ok()
            .and_then(|q| U1Irrep::new(q).ok())
            .ok_or_else(|| unrepresentable(rule, self.0))
    }
}

impl IntoSector<ZN, marker::Value> for Charge {
    fn into_sector(self, rule: &ZN) -> Result<ZNIrrep, FusionAlgebraError> {
        ZNIrrep::new(self.0, rule.category().modulus()).map_err(|_| unrepresentable(rule, self.0))
    }
}

impl IntoSector<CU1, marker::Value> for (HalfInt, u8) {
    fn into_sector(self, rule: &CU1) -> Result<CU1Irrep, FusionAlgebraError> {
        CU1Irrep::new(self.0, self.1).map_err(|_| unrepresentable(rule, self))
    }
}

/// The object at position `index` of an anyon table, as in
/// `GradedSpace::new(Anyon::fibonacci(), [(object(1), 1)])`; `0` is the unit.
/// [`Anyon::fibonacci`] and [`Anyon::ising`] list their objects.
///
/// The position is the object's [`SectorId`] under an [`Anyon`] rule. Only the
/// rule knows how many objects there are, so an index past the last one is
/// rejected where the rule receives it, with
/// [`FusionAlgebraError::InvalidSector`].
pub const fn object(index: usize) -> SectorId {
    SectorId::new(index)
}

impl IntoSector<Anyon, marker::Value> for SectorId {
    fn into_sector(self, rule: &Anyon) -> Result<crate::TableObject, FusionAlgebraError> {
        rule.decode_sector(self)
    }
}

#[cfg(test)]
mod tests;
