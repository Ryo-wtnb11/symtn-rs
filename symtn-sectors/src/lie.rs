use fusion_symbols::{
    category::{CgcBlock, FusionCategory, FusionStyle, GroupRepresentations},
    lie::{GroupError, GroupId, HalfInt, LieError, LieGroup, LieIrrep, RootSystem},
};
use std::borrow::Cow;

use crate::into_sector::marker::Value;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, PoisonError, RwLock};

use crate::category_rule::{forward, fusion_algebra_error, AdapterAccess};
use crate::{
    BraidingStyleKind, CanonicalUnitAdmission, CategoryAdapterError, CategoryCodec,
    CategoryFailure, CheckedCanonicalUnitFusionRule, CheckedFusionAlgebra, CheckedGenericFusion,
    CheckedGenericPivotal, CheckedGenericRigidSymbols, FusionAlgebraError, FusionStyleKind,
    GenericFArray, GenericFusion, GenericRMatrix, IntoSector, MultiplicityFreeFusion,
    PhysicalBasisError, PhysicalFusionBasis, RuleIdentity, SectorCodec, SectorId, SectorOrderKey,
    SectorVec, SymbolShapeError, TypedSectorAdmission,
};

/// Compact Lie-group rule over the fusion-symbols category adapter, admitted
/// in mode `M`.
///
/// [`Lie::su2`] and [`Lie::su`] build SU(N); [`Lie::multiplicity_free`] and
/// [`Lie::generic`] take the [`GroupId`] of any group.
///
/// `M` is [`GenericFusion`] or [`MultiplicityFreeFusion`], as TensorKit fixes
/// a sector type's `FusionStyle`:
///
/// - checked Generic admits every group fusion-symbols executes and runs
///   every rank, rank one included, on the multiplicity path, with
///   [`LieRuleError`];
/// - multiplicity-free admits a group whose fusion-symbols fusion style is
///   `Unique` or `Simple` (tori, rank-one groups, D(2), U(2), and their
///   products), with [`FusionAlgebraError`] and the
///   multiplicity-free provider traits. [`Self::multiplicity_free`] refuses
///   a `Generic` group such as SU(3) with
///   [`LieRuleError::IncompatibleFusionStyle`].
///
/// ```
/// use symtn_sectors::{spin, FusionRule, Lie, SectorCodec};
///
/// let su2 = Lie::su2();
/// let half = su2.encode_sector(&su2.category().irrep_spin(spin(1) / 2)?)?;
/// assert_eq!(su2.nsymbol(half, half, su2.vacuum()), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// The typed label is fusion-symbols' [`LieIrrep`], built by
/// [`LieGroup::irrep`], [`LieGroup::irrep_with_charges`] or
/// [`LieGroup::irrep_spin`] on the rule's category. The private codec ranks
/// Dynkin labels then zigzag-mapped torus charges by graded total then
/// lexicographic order (see [`Self::encode_irrep_with_charges`]), orders
/// channels by encoded id, and constructs the category eagerly. The id map is
/// the same in both modes.
///
/// [`CheckedGenericFusion::sector_order_key`] is not the id: it is the
/// TensorKit `ProductSector` key of the group's factors in [`GroupId`] order.
/// A simple factor contributes its own graded-lexicographic Dynkin rank
/// (SUNRepresentations' `findindex - 1` for SU(N), the Dynkin label for
/// SU(2)), D(2) its two A1 labels, and each torus charge its TensorKit
/// `U1Irrep` `findindex - 1` (`4q - 1` for `q > 0`, else `4|q|`). A single
/// simple factor's key is therefore its id.
///
/// Multiplicity-free mode implements
/// [`PhysicalFusionBasis`] (see that impl); the
/// checked Generic mode provides no physical expansion.
///
/// The rule's [`RuleIdentity`] is its mode and [`GroupId`] value: rules over
/// equal groups in one mode have equal identities whatever constructor or
/// lattice basis built them, and share structure-cache entries, also after
/// every rule over one of them is dropped.
pub struct Lie<M> {
    codec: LieCodec<M>,
    identity: RuleIdentity,
    category: LieGroup,
}

impl<M> Clone for Lie<M> {
    fn clone(&self) -> Self {
        Self {
            codec: self.codec.clone(),
            identity: self.identity.clone(),
            category: self.category.clone(),
        }
    }
}

impl<M> fmt::Debug for Lie<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lie")
            .field("mode", &std::any::type_name::<M>())
            .field("category", &self.category)
            .finish_non_exhaustive()
    }
}

pub(crate) struct LieCodec<M> {
    group: GroupId,
    // Why no table for a group with one coordinate (a rank-one simple factor
    // or a rank-one torus): fusion-symbols stores its irrep inline, so
    // rebuilding it from the id's coordinate costs one admission check,
    // while a table lookup hashes the whole `LieIrrep`, `GroupId` included,
    // under a lock. Every other group keeps the table: its irreps carry
    // root-data payloads (or a composite of factors) that are costly to
    // rebuild per query.
    irreps: Option<Arc<IrrepTable>>,
    // Why cached: `GroupId` sums its root-system ranks per call, and every
    // id conversion needs the split between Dynkin labels and charges.
    semisimple_rank: usize,
    coordinate_count: usize,
    mode: PhantomData<fn() -> M>,
}

impl<M> Clone for LieCodec<M> {
    fn clone(&self) -> Self {
        Self {
            group: self.group.clone(),
            irreps: self.irreps.clone(),
            semisimple_rank: self.semisimple_rank,
            coordinate_count: self.coordinate_count,
            mode: PhantomData,
        }
    }
}

impl<M> fmt::Debug for LieCodec<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LieCodec")
            .field("group", &self.group)
            .finish_non_exhaustive()
    }
}

mod sealed {
    use super::*;

    /// The admission modes of [`Lie`], with the error each
    /// reports. The codec computes in [`LieRuleError`]; a mode
    /// translates it at the provider boundary.
    pub trait LieAdmissionMode: 'static {
        type Error: std::error::Error + Send + Sync + 'static;
        const MULTIPLICITY_FREE: bool;

        /// An id that names no admitted irrep.
        fn sector_error(sector: SectorId, error: LieRuleError) -> Self::Error;
        /// An irrep that has no id.
        fn label_error(rule: &RuleIdentity, label: &LieIrrep, error: LieRuleError) -> Self::Error;
        /// A plain input value (Dynkin labels, then charges) that names no
        /// irrep of the group.
        fn input_error(rule: &RuleIdentity, labels: &[i64], error: LieRuleError) -> Self::Error;
        /// A fusion outcome of `left x right` that has no id.
        fn outcome_error(left: SectorId, right: SectorId, error: LieRuleError) -> Self::Error;
        /// A category or adapter failure; `generic` is the checked Generic
        /// translation.
        fn adapter_error(
            inputs: &[SectorId],
            error: CategoryAdapterError<LieError>,
            generic: impl FnOnce(CategoryAdapterError<LieError>) -> LieRuleError,
        ) -> Self::Error;
    }
}
use sealed::LieAdmissionMode;

impl LieAdmissionMode for GenericFusion {
    type Error = LieRuleError;
    const MULTIPLICITY_FREE: bool = false;

    fn sector_error(_: SectorId, error: LieRuleError) -> Self::Error {
        error
    }
    fn label_error(_: &RuleIdentity, _: &LieIrrep, error: LieRuleError) -> Self::Error {
        error
    }
    fn input_error(_: &RuleIdentity, _: &[i64], error: LieRuleError) -> Self::Error {
        error
    }
    fn outcome_error(_: SectorId, _: SectorId, error: LieRuleError) -> Self::Error {
        error
    }
    fn adapter_error(
        _: &[SectorId],
        error: CategoryAdapterError<LieError>,
        generic: impl FnOnce(CategoryAdapterError<LieError>) -> LieRuleError,
    ) -> Self::Error {
        generic(error)
    }
}

/// Whether a codec failure means that a label or id lies outside the
/// codec's or fusion-symbols' domain, rather than a provider failure.
fn outside_domain(error: &LieRuleError) -> bool {
    matches!(
        error,
        LieRuleError::DecodeOverflow { .. }
            | LieRuleError::UnrepresentableLabel { .. }
            | LieRuleError::Provider(
                LieError::InvalidLabel | LieError::NotAdmissible | LieError::LabelOverflow
            )
    )
}

fn category_failure(error: LieRuleError) -> FusionAlgebraError {
    FusionAlgebraError::CategoryFailure(CategoryFailure::new(error))
}

/// The multiplicity-free vocabulary, as [`EnumeratedCodec`](crate::EnumeratedCodec)
/// reports it: an id outside the domain is `InvalidSector`, a label without an
/// id `UnrepresentableSectorLabel`, an unencodable or overflowing fusion
/// outcome `FusionNotRepresentable`, and every other failure a
/// `CategoryFailure` keeping its source.
impl LieAdmissionMode for MultiplicityFreeFusion {
    type Error = FusionAlgebraError;
    const MULTIPLICITY_FREE: bool = true;

    fn sector_error(sector: SectorId, error: LieRuleError) -> Self::Error {
        if outside_domain(&error) {
            FusionAlgebraError::InvalidSector { sector }
        } else {
            category_failure(error)
        }
    }
    fn label_error(rule: &RuleIdentity, label: &LieIrrep, error: LieRuleError) -> Self::Error {
        if outside_domain(&error) {
            FusionAlgebraError::UnrepresentableSectorLabel {
                rule: rule.clone(),
                label: format!("{label:?}"),
            }
        } else {
            category_failure(error)
        }
    }
    fn input_error(rule: &RuleIdentity, labels: &[i64], error: LieRuleError) -> Self::Error {
        if outside_domain(&error) {
            FusionAlgebraError::UnrepresentableSectorLabel {
                rule: rule.clone(),
                label: format!("{labels:?}"),
            }
        } else {
            category_failure(error)
        }
    }
    fn outcome_error(left: SectorId, right: SectorId, error: LieRuleError) -> Self::Error {
        if outside_domain(&error) {
            FusionAlgebraError::FusionNotRepresentable { left, right }
        } else {
            category_failure(error)
        }
    }
    fn adapter_error(
        inputs: &[SectorId],
        error: CategoryAdapterError<LieError>,
        _: impl FnOnce(CategoryAdapterError<LieError>) -> LieRuleError,
    ) -> Self::Error {
        match (&error, inputs) {
            (CategoryAdapterError::Provider(LieError::LabelOverflow), &[left, right]) => {
                FusionAlgebraError::FusionNotRepresentable { left, right }
            }
            _ => fusion_algebra_error(error),
        }
    }
}

/// Most sectors one rule interns. A full table still answers every query:
/// misses are converted per call.
const IRREP_TABLE_CAPACITY: usize = 1 << 16;

/// Interned `SectorId <-> fusion-symbols Irrep` pairs and duals of one Lie-group rule.
///
/// The codec is a bijection between admitted ids and group irreps, fixed by `GroupId`, so
/// either side is a complete key for the other, and the dual is a function of
/// the id. Entries are immutable once inserted and only successful
/// conversions are stored, so errors are recomputed per call. At most
/// [`IRREP_TABLE_CAPACITY`] pairs, each one provider `Arc<LieIrrep>` shared
/// by both maps, and as many dual entries. Clones of a rule share the table;
/// readers take a shared lock.
#[derive(Default)]
struct IrrepTable(RwLock<IrrepMaps>);

#[derive(Default)]
struct IrrepMaps {
    by_id: HashMap<SectorId, Arc<LieIrrep>>,
    by_irrep: HashMap<Arc<LieIrrep>, SectorId>,
    duals: HashMap<SectorId, SectorId>,
}

impl fmt::Debug for IrrepTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrrepTable").finish_non_exhaustive()
    }
}

impl IrrepTable {
    fn by_id(&self, sector: SectorId) -> Option<LieIrrep> {
        let maps = self.0.read().unwrap_or_else(PoisonError::into_inner);
        maps.by_id.get(&sector).map(|irrep| LieIrrep::clone(irrep))
    }

    fn by_irrep(&self, irrep: &LieIrrep) -> Option<SectorId> {
        let maps = self.0.read().unwrap_or_else(PoisonError::into_inner);
        maps.by_irrep.get(irrep).copied()
    }

    fn contains(&self, sector: SectorId) -> bool {
        let maps = self.0.read().unwrap_or_else(PoisonError::into_inner);
        maps.by_id.contains_key(&sector)
    }

    fn dual(&self, sector: SectorId) -> Option<SectorId> {
        let maps = self.0.read().unwrap_or_else(PoisonError::into_inner);
        maps.duals.get(&sector).copied()
    }

    /// Records `sector <-> dual`; duality is an involution.
    fn insert_dual(&self, sector: SectorId, dual: SectorId) {
        let mut maps = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if maps.duals.len() < IRREP_TABLE_CAPACITY - usize::from(sector != dual) {
            maps.duals.insert(sector, dual);
            maps.duals.insert(dual, sector);
        }
    }

    /// Records a pair and returns the interned irrep (the first one inserted
    /// when threads race on the same sector).
    ///
    /// Why callers insert only fusion-symbols-admitted irreps (built by
    /// `LieGroup::irrep` or returned by the category): encode and decode skip
    /// lattice admission on a hit, so an excluded label in this table would
    /// silently become a sector. Every path's hole rejection rests on it.
    fn insert(&self, sector: SectorId, irrep: LieIrrep) -> LieIrrep {
        let mut maps = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = maps.by_id.get(&sector) {
            return LieIrrep::clone(existing);
        }
        if maps.by_id.len() < IRREP_TABLE_CAPACITY {
            let shared = Arc::new(irrep.clone());
            maps.by_id.insert(sector, shared.clone());
            maps.by_irrep.insert(shared, sector);
        }
        irrep
    }
}

// The identity and the irrep table are pure functions of the mode and
// `GroupId`, so equality and hashing ignore them.
impl<M> PartialEq for Lie<M> {
    fn eq(&self, other: &Self) -> bool {
        self.codec.group == other.codec.group
    }
}
impl<M> Eq for Lie<M> {}
impl<M> std::hash::Hash for Lie<M> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.codec.group.hash(state);
    }
}

/// Failure at the Lie-group label/provider boundary.
#[derive(Debug)]
pub enum LieRuleError {
    /// [`Lie::su`] of 2: SU(2) is multiplicity-free, so [`Lie::su2`] builds
    /// it.
    Su2IsMultiplicityFree,
    /// The arguments name no group.
    Group(GroupError),
    /// The group needs a symtn feature that is off in this build.
    MissingFeature {
        /// Name of the symtn feature.
        feature: &'static str,
    },
    /// Multiplicity-free admission of a group whose fusion has multiplicity.
    IncompatibleFusionStyle {
        actual: FusionStyle,
    },
    /// Semisimple plus torus rank exceeds this platform's label buffers.
    RankNotRepresentable {
        rank: usize,
    },
    LabelAllocation {
        len: usize,
        source: std::collections::TryReserveError,
    },
    /// A label slice has the wrong length: the Dynkin labels are checked
    /// first, then the charges, and the first mismatch is reported.
    LabelLength {
        expected: usize,
        found: usize,
    },
    NegativeLabel {
        index: usize,
        value: i64,
    },
    /// The label (Dynkin labels, then charges) is representable neither by
    /// this codec's `usize` ids nor by fusion-symbols.
    UnrepresentableLabel {
        labels: Vec<i64>,
    },
    DecodeOverflow {
        sector: SectorId,
    },
    DimensionNotRepresentable {
        sector: SectorId,
    },
    /// Returned symbol storage length disagrees with the logical N axes.
    MalformedSymbolData(SymbolShapeError),
    /// Returned symbol axes disagree with the fusion multiplicities.
    MalformedSymbolAxes {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    Provider(LieError),
}

impl fmt::Display for LieRuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Su2IsMultiplicityFree => f.write_str(
                "SU(2) is multiplicity-free: use `Lie::su2()`, or \
                 `Lie::generic(GroupId::su(2)?)` for the generic path",
            ),
            Self::Group(error) => error.fmt(f),
            Self::MissingFeature { feature } => {
                write!(f, "this Lie group needs symtn's `{feature}` feature")
            }
            Self::IncompatibleFusionStyle { actual } => write!(
                f,
                "multiplicity-free admission requires a multiplicity-free group, got {actual:?} fusion"
            ),
            Self::RankNotRepresentable { rank } => {
                write!(
                    f,
                    "{rank} label coordinates exceed this platform's Vec limit"
                )
            }
            Self::LabelAllocation { len, source } => {
                write!(f, "could not allocate {len} label coordinates: {source}")
            }
            Self::LabelLength { expected, found } => {
                write!(
                    f,
                    "expected {expected} entries in the first mismatched label slice \
                     (Dynkin labels, then charges), got {found}"
                )
            }
            Self::NegativeLabel { index, value } => {
                write!(f, "Dynkin label {index} is negative ({value})")
            }
            Self::UnrepresentableLabel { labels } => {
                write!(
                    f,
                    "label {labels:?} (Dynkin labels, then charges) is not representable \
                     by this codec or fusion-symbols"
                )
            }
            Self::DecodeOverflow { sector } => {
                write!(
                    f,
                    "SectorId {} cannot be decoded by this Lie-group codec",
                    sector.id()
                )
            }
            Self::DimensionNotRepresentable { sector } => write!(
                f,
                "exact dimension for SectorId {} is not a finite positive f64",
                sector.id()
            ),
            Self::MalformedSymbolData(error) => {
                write!(f, "malformed provider symbol data: {error}")
            }
            Self::MalformedSymbolAxes { expected, actual } => write!(
                f,
                "provider symbol axes {actual:?} disagree with the fusion multiplicities {expected:?}"
            ),
            Self::Provider(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LieRuleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Group(error) => error.source(),
            Self::LabelAllocation { source, .. } => source.source(),
            Self::MalformedSymbolData(error) => error.source(),
            Self::Provider(error) => error.source(),
            _ => None,
        }
    }
}

fn provider_error(error: LieError) -> LieRuleError {
    LieRuleError::Provider(error)
}

/// A category construction failure. A symtn user cannot enable a
/// fusion-symbols feature, so a missing `lie-generated` is reported as
/// symtn's `cgc-gen`, which forwards it.
fn construction_error(error: LieError) -> LieRuleError {
    match error {
        LieError::Unsupported {
            requires: "lie-generated",
        } => LieRuleError::MissingFeature { feature: "cgc-gen" },
        error => provider_error(error),
    }
}

impl Lie<GenericFusion> {
    /// The SU(`n`) rule for `n >= 3`, whose fusion has multiplicity; the
    /// same rule as [`Lie::generic`] of `GroupId::su(n)`.
    ///
    /// # Errors
    ///
    /// [`LieRuleError::Su2IsMultiplicityFree`] for `n == 2`: use
    /// [`Lie::su2`]. [`LieRuleError::Group`] for `n < 2`. Without the
    /// `cgc-gen` feature, a default feature of `symtn`, every `n >= 3` fails
    /// as [`Lie::generic`] does.
    pub fn su(n: usize) -> Result<Self, LieRuleError> {
        if n == 2 {
            return Err(LieRuleError::Su2IsMultiplicityFree);
        }
        Self::generic(GroupId::su(n).map_err(LieRuleError::Group)?)
    }

    /// Constructs a checked Generic rule and eagerly checks provider support
    /// for the full group.
    ///
    /// Every group that fusion-symbols' [`LieGroup::new`] executes is
    /// admitted: simple groups of every type, A–G (D2 included), semisimple
    /// groups, tori, U(n) and semisimple×torus central quotients, whatever
    /// their fusion style. A group it rejects returns
    /// [`LieRuleError::Provider`] with its `LieError`. Without the
    /// `cgc-gen` feature, a default feature of `symtn`, fusion-symbols
    /// executes only A1, B1, C1 and D2 factors (with tori), and every other
    /// group returns [`LieRuleError::MissingFeature`].
    ///
    /// The `RankNotRepresentable` bound covers this rule's label buffers only.
    /// The rule's identity records the canonical [`GroupId`]'s hash input
    /// once (its root systems, torus rank and sparse lattice basis) and
    /// compares it in full, without materializing the character lattice; the
    /// fusion-symbols category's own construction cost for a large rank is
    /// fusion-symbols'.
    pub fn generic(group: GroupId) -> Result<Self, LieRuleError> {
        Self::admit(group)
    }
}

impl Lie<MultiplicityFreeFusion> {
    /// The SU(2) rule; the same rule as [`Lie::multiplicity_free`] of
    /// `GroupId::su(2)`.
    ///
    /// Its type, to write in a struct or a signature, is
    /// `Lie<MultiplicityFreeFusion>`, so an SU(2) tensor is a
    /// `Tensor<Lie<MultiplicityFreeFusion>, f64>`.
    ///
    /// ```
    /// use symtn_sectors::{Lie, MultiplicityFreeFusion};
    ///
    /// struct Chain {
    ///     rule: Lie<MultiplicityFreeFusion>,
    /// }
    /// let chain = Chain { rule: Lie::su2() };
    /// # let _ = chain.rule;
    /// ```
    pub fn su2() -> Self {
        // SU(2) is one A1 factor: its rank is representable, its fusion is
        // `Simple`, and fusion-symbols executes A1 in every build.
        GroupId::su(2)
            .map_err(LieRuleError::Group)
            .and_then(Self::multiplicity_free)
            .expect("SU(2) is a multiplicity-free group of every build")
    }

    /// Constructs a multiplicity-free rule: as [`Lie::generic`],
    /// but admits only a group whose fusion-symbols fusion style is `Unique`
    /// or `Simple`; any other style returns
    /// [`LieRuleError::IncompatibleFusionStyle`].
    pub fn multiplicity_free(group: GroupId) -> Result<Self, LieRuleError> {
        Self::admit(group)
    }
}

impl<M: LieAdmissionMode> Lie<M> {
    fn admit(group: GroupId) -> Result<Self, LieRuleError> {
        let rank = group.semisimple_rank().saturating_add(group.torus_rank());
        if rank > isize::MAX as usize / size_of::<i64>() {
            return Err(LieRuleError::RankNotRepresentable { rank });
        }
        let category = LieGroup::new(group.clone()).map_err(construction_error)?;
        match category.fusion_style() {
            FusionStyle::Unique | FusionStyle::Simple => {}
            actual if M::MULTIPLICITY_FREE => {
                return Err(LieRuleError::IncompatibleFusionStyle { actual })
            }
            _ => {}
        }
        // Why the mode and group are a complete key: the codec and its
        // conventions are fixed by the rule type, and the provider data by
        // the group and this build.
        let identity = RuleIdentity::of_value::<Self, GroupId>(&group);
        let irreps = (rank != 1).then(Arc::default);
        let semisimple_rank = group.semisimple_rank();
        Ok(Self {
            codec: LieCodec {
                group,
                irreps,
                semisimple_rank,
                coordinate_count: rank,
                mode: PhantomData,
            },
            identity,
            category,
        })
    }

    /// The fusion-symbols category, whose [`LieGroup::irrep`],
    /// [`LieGroup::irrep_with_charges`] and [`LieGroup::irrep_spin`] build
    /// the typed labels.
    pub fn category(&self) -> &LieGroup {
        &self.category
    }

    /// Returns the complete root datum and character lattice.
    pub fn group_id(&self) -> &GroupId {
        &self.codec.group
    }

    /// The irrep that `build` makes on the category, or the mode's input
    /// error naming `labels` (Dynkin labels, then charges).
    fn irrep_from_input(
        &self,
        labels: impl FnOnce() -> Vec<i64>,
        build: impl FnOnce(&LieGroup) -> Result<LieIrrep, LieError>,
    ) -> Result<LieIrrep, M::Error> {
        build(&self.category).map_err(|error| {
            let labels = labels();
            let error = match error {
                LieError::InvalidLabel | LieError::NotAdmissible | LieError::LabelOverflow => {
                    LieRuleError::UnrepresentableLabel {
                        labels: labels.clone(),
                    }
                }
                other => provider_error(other),
            };
            M::input_error(&self.identity, &labels, error)
        })
    }

    /// Encodes an admitted irrep of any group, given as fusion-symbols'
    /// [`LieGroup::irrep_with_charges`] takes it: nonnegative Dynkin labels in
    /// root-system order and signed torus charges.
    ///
    /// Ids rank all coordinates by total grade, then lexicographically: the
    /// Dynkin labels as they are, then each charge zigzag-mapped
    /// (`0, 1, -1, 2, -2, ...` to `0, 1, 2, 3, 4, ...`). Labels the group's
    /// character lattice excludes are holes in the id space. Labels whose id
    /// overflows `usize`, or that fusion-symbols cannot represent, return
    /// [`LieRuleError::UnrepresentableLabel`].
    pub fn encode_irrep_with_charges(
        &self,
        dynkin: &[i64],
        charges: &[i64],
    ) -> Result<SectorId, LieRuleError> {
        self.codec.encode_irrep(self.category(), dynkin, charges)
    }
}

/// Graded-lexicographic coordinate of a torus charge: `0, 1, -1, 2, -2, ...`
/// map to `0, 1, 2, 3, 4, ...`, the index of fusion-symbols' U(1) enumeration
/// (TensorKitSectors' `U1Irrep` order, not its `findindex`).
fn zigzag(charge: i64) -> Option<usize> {
    let doubled = usize::try_from(charge.unsigned_abs())
        .ok()?
        .checked_mul(2)?;
    Some(if charge > 0 { doubled - 1 } else { doubled })
}

fn unzigzag(coordinate: usize) -> Option<i64> {
    let magnitude = i64::try_from(coordinate.div_ceil(2)).ok()?;
    Some(if coordinate % 2 == 1 {
        magnitude
    } else {
        -magnitude
    })
}

fn joined(dynkin: &[i64], charges: &[i64]) -> Vec<i64> {
    dynkin.iter().chain(charges).copied().collect()
}

/// fusion-symbols' `LabelOverflow` on a label is this codec's unrepresentable label.
fn label_error(error: LieError, dynkin: &[i64], charges: &[i64]) -> LieRuleError {
    match error {
        LieError::LabelOverflow => LieRuleError::UnrepresentableLabel {
            labels: joined(dynkin, charges),
        },
        error => provider_error(error),
    }
}

impl<M> LieCodec<M> {
    fn semisimple_rank(&self) -> usize {
        self.semisimple_rank
    }

    fn coordinate_count(&self) -> usize {
        self.coordinate_count
    }

    // Arithmetic gives the id. Lattice admission and representability are
    // fusion-symbols' `irrep`, run once per interned sector, or per call for
    // a table-free group: the rank is a bijection on all coordinate vectors,
    // so an interned id names this very, already admitted, label, and a warm
    // encode allocates nothing.
    fn encode_irrep(
        &self,
        category: &LieGroup,
        dynkin: &[i64],
        charges: &[i64],
    ) -> Result<SectorId, LieRuleError> {
        self.check_labels(dynkin, charges)?;
        let sector = self.encode_coordinates(
            || {
                let dynkin = dynkin.iter().map(|&x| usize::try_from(x).ok());
                dynkin.chain(charges.iter().map(|&q| zigzag(q)))
            },
            || joined(dynkin, charges),
        )?;
        if !self
            .irreps
            .as_ref()
            .is_some_and(|table| table.contains(sector))
        {
            self.admitted(category, sector, dynkin, charges)?;
        }
        Ok(sector)
    }

    /// The fusion-symbols irrep of decoded coordinates, interned when the
    /// group has a table.
    fn admitted(
        &self,
        category: &LieGroup,
        sector: SectorId,
        dynkin: &[i64],
        charges: &[i64],
    ) -> Result<LieIrrep, LieRuleError> {
        let irrep = category
            .irrep_with_charges(dynkin, charges)
            .map_err(|error| label_error(error, dynkin, charges))?;
        Ok(match &self.irreps {
            Some(table) => table.insert(sector, irrep),
            None => irrep,
        })
    }

    // Compute the grade and lexicographic rank without materializing labels.
    // `None` coordinates are unrepresentable.
    fn encode_coordinates<I: Iterator<Item = Option<usize>>>(
        &self,
        coordinates: impl Fn() -> I,
        labels: impl Fn() -> Vec<i64>,
    ) -> Result<SectorId, LieRuleError> {
        graded_lex_rank(self.coordinate_count(), coordinates)
            .map(SectorId::new)
            .ok_or_else(|| LieRuleError::UnrepresentableLabel { labels: labels() })
    }

    /// TensorKit `ProductSector` positions of the factors, in [`GroupId`]
    /// order: each simple factor's graded-lexicographic Dynkin rank (D(2) as
    /// its two A1 labels), then each charge's `U1Irrep` `findindex - 1`.
    /// `None` when a position does not fit.
    fn order_key<D: Iterator<Item = i64>, Q: Iterator<Item = i64>>(
        &self,
        dynkin: impl Fn() -> D,
        charges: Q,
    ) -> Option<SectorOrderKey> {
        let mut key: Option<SectorOrderKey> = None;
        let mut push = |position: u64| {
            let factor = SectorOrderKey::position(position);
            key = Some(match key.take() {
                Some(key) => SectorOrderKey::product(key, factor),
                None => factor,
            });
        };
        let mut offset = 0;
        for &root in self.group.root_systems() {
            let rank = root.rank();
            let block = || {
                dynkin()
                    .skip(offset)
                    .take(rank)
                    .map(|x| usize::try_from(x).ok())
            };
            if root == RootSystem::D(2) {
                for label in block() {
                    push(u64::try_from(label?).ok()?);
                }
            } else {
                push(u64::try_from(graded_lex_rank(rank, block)?).ok()?);
            }
            offset += rank;
        }
        for charge in charges {
            push(crate::abelian::u1_order_position(charge)?);
        }
        // The coordinate-free group's only sector.
        Some(key.unwrap_or_else(|| SectorOrderKey::position(0)))
    }

    /// The single coordinate of a one-coordinate group's id: the Dynkin
    /// label itself, or the unzigzagged charge.
    fn single_coordinate(&self, sector: SectorId) -> Result<i64, LieRuleError> {
        let coordinate = if self.semisimple_rank() == 1 {
            i64::try_from(sector.id()).ok()
        } else {
            unzigzag(sector.id())
        };
        coordinate.ok_or(LieRuleError::DecodeOverflow { sector })
    }

    /// Decodes a `SectorId` with bounded binary searches over the grade and
    /// each coordinate. Lattice admission and representability are the
    /// caller's, through fusion-symbols' `irrep`.
    fn decode_coordinates(&self, sector: SectorId) -> Result<(Vec<i64>, Vec<i64>), LieRuleError> {
        let id = sector.id();
        let r = self.semisimple_rank();
        let n = self.coordinate_count();
        let mut low = 0usize;
        let mut high = id;
        while low < high {
            let mid = low + (high - low) / 2;
            if count_before_grade(mid + 1, n, id).is_exceeded() {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        let grade = low;
        let before = if grade == 0 {
            0
        } else {
            count_before_grade(grade, n, id)
                .exact()
                .ok_or(LieRuleError::DecodeOverflow { sector })?
        };
        let mut residual = id - before;
        let mut remaining = grade;
        let mut dynkin = Vec::new();
        dynkin
            .try_reserve_exact(r)
            .map_err(|source| LieRuleError::LabelAllocation { len: r, source })?;
        let mut charges = Vec::new();
        charges
            .try_reserve_exact(n - r)
            .map_err(|source| LieRuleError::LabelAllocation { len: n - r, source })?;
        for index in 0..n {
            let tail = n - index - 1;
            let mut low = 0usize;
            let mut high = remaining;
            while low < high {
                let mid = low + (high - low).div_ceil(2);
                match prefix_count(remaining, tail, mid, residual) {
                    Some(Capped::Exact(count)) if count <= residual => low = mid,
                    _ => high = mid - 1,
                }
            }
            let skipped = prefix_count(remaining, tail, low, residual)
                .and_then(Capped::exact)
                .ok_or(LieRuleError::DecodeOverflow { sector })?;
            residual -= skipped;
            let label = if index < r {
                i64::try_from(low).ok()
            } else {
                unzigzag(low)
            };
            let label = label.ok_or(LieRuleError::DecodeOverflow { sector })?;
            if index < r {
                dynkin.push(label);
            } else {
                charges.push(label);
            }
            remaining -= low;
        }
        // A coordinate-free (trivial) group has the single id 0.
        if residual != 0 || remaining != 0 {
            return Err(LieRuleError::DecodeOverflow { sector });
        }
        Ok((dynkin, charges))
    }

    fn check_labels(&self, dynkin: &[i64], charges: &[i64]) -> Result<(), LieRuleError> {
        for (labels, expected) in [
            (dynkin, self.semisimple_rank()),
            (charges, self.group.torus_rank()),
        ] {
            if labels.len() != expected {
                return Err(LieRuleError::LabelLength {
                    expected,
                    found: labels.len(),
                });
            }
        }
        if let Some((index, &value)) = dynkin.iter().enumerate().find(|(_, &x)| x < 0) {
            return Err(LieRuleError::NegativeLabel { index, value });
        }
        Ok(())
    }

    fn irrep(&self, category: &LieGroup, sector: SectorId) -> Result<LieIrrep, LieRuleError> {
        let Some(table) = &self.irreps else {
            let coordinate = [self.single_coordinate(sector)?];
            let (dynkin, charges) = coordinate.split_at(self.semisimple_rank());
            return self.admitted(category, sector, dynkin, charges);
        };
        if let Some(irrep) = table.by_id(sector) {
            return Ok(irrep);
        }
        let (dynkin, charges) = self.decode_coordinates(sector)?;
        self.admitted(category, sector, &dynkin, &charges)
    }

    fn sector(
        &self,
        category: &LieGroup,
        irrep: Cow<'_, LieIrrep>,
    ) -> Result<SectorId, LieRuleError> {
        if !category.contains(&irrep) {
            return Err(provider_error(LieError::InvalidLabel));
        }
        if let Some(sector) = self
            .irreps
            .as_ref()
            .and_then(|table| table.by_irrep(&irrep))
        {
            return Ok(sector);
        }
        let sector = self.encode_coordinates(
            || {
                let dynkin = irrep.dynkin().map(|x| usize::try_from(x).ok());
                dynkin.chain(irrep.charges().map(zigzag))
            },
            || irrep.dynkin().chain(irrep.charges()).collect(),
        )?;
        if let Some(table) = &self.irreps {
            table.insert(sector, irrep.into_owned());
        }
        Ok(sector)
    }

    /// Coordinate-wise sum of two decoded labels: the highest weight of their
    /// tensor product, which carries any coordinate a fusion overflowed.
    fn highest_weight_sum(&self, left: SectorId, right: SectorId) -> Option<Vec<i64>> {
        let (left_dynkin, left_charges) = self.decode_coordinates(left).ok()?;
        let (right_dynkin, right_charges) = self.decode_coordinates(right).ok()?;
        left_dynkin
            .iter()
            .chain(&left_charges)
            .zip(right_dynkin.iter().chain(&right_charges))
            .map(|(a, b)| a.checked_add(*b))
            .collect()
    }

    /// The order key of `id`; `None` when it decodes to no label with a key.
    fn try_sector_order_key(&self, id: SectorId) -> Option<SectorOrderKey> {
        let Some(table) = &self.irreps else {
            let coordinate = [self.single_coordinate(id).ok()?];
            let (dynkin, charges) = coordinate.split_at(self.semisimple_rank());
            return self.order_key(|| dynkin.iter().copied(), charges.iter().copied());
        };
        match table.by_id(id) {
            Some(irrep) => self.order_key(|| irrep.dynkin(), irrep.charges()),
            None => self
                .decode_coordinates(id)
                .ok()
                .and_then(|(dynkin, charges)| {
                    self.order_key(|| dynkin.iter().copied(), charges.into_iter())
                }),
        }
    }

    fn generic_map_error(
        &self,
        inputs: &[SectorId],
        error: CategoryAdapterError<LieError>,
    ) -> LieRuleError {
        match error {
            CategoryAdapterError::Provider(LieError::LabelOverflow) => match inputs {
                &[left, right] => self
                    .highest_weight_sum(left, right)
                    .map_or(provider_error(LieError::LabelOverflow), |labels| {
                        LieRuleError::UnrepresentableLabel { labels }
                    }),
                _ => provider_error(LieError::LabelOverflow),
            },
            CategoryAdapterError::Provider(error) => provider_error(error),
            CategoryAdapterError::DimensionNotRepresentable { sector } => {
                LieRuleError::DimensionNotRepresentable { sector }
            }
            CategoryAdapterError::MalformedSymbolData(error) => {
                LieRuleError::MalformedSymbolData(error)
            }
            CategoryAdapterError::MalformedSymbolAxes { expected, actual } => {
                LieRuleError::MalformedSymbolAxes { expected, actual }
            }
            CategoryAdapterError::ForeignObject { .. } => {
                provider_error(fusion_symbols::lie::LieError::InvalidLabel)
            }
            CategoryAdapterError::NoBraiding => {
                provider_error(fusion_symbols::lie::LieError::Unsupported {
                    requires: "braiding",
                })
            }
        }
    }
}

impl<M: LieAdmissionMode> LieCodec<M> {
    fn dual<'a>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        sector: SectorId,
    ) -> Result<SectorId, M::Error> {
        if let Some(dual) = self.irreps.as_ref().and_then(|table| table.dual(sector)) {
            return Ok(dual);
        }
        let object = crate::category_rule::member_object(self, category, sector)?;
        let dual = self
            .sector(category(), Cow::Owned(category().dual(&object)))
            .map_err(|error| M::sector_error(sector, error))?;
        if let Some(table) = &self.irreps {
            table.insert_dual(sector, dual);
        }
        Ok(dual)
    }
}

impl<M: LieAdmissionMode> CategoryCodec<LieGroup> for LieCodec<M> {
    type Sector = LieIrrep;
    type Error = M::Error;
    type Mode = M;
    type Unit = CanonicalUnitAdmission;

    fn encode_label<'a>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        rule: &RuleIdentity,
        label: &LieIrrep,
    ) -> Result<SectorId, M::Error> {
        self.sector_id(category, rule, label)
    }

    fn decode_label<'a>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        id: SectorId,
    ) -> Result<LieIrrep, M::Error> {
        self.object(category, id)
    }

    fn object<'a>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        id: SectorId,
    ) -> Result<LieIrrep, M::Error> {
        self.irrep(category(), id)
            .map_err(|error| M::sector_error(id, error))
    }

    fn sector_id<'a>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        rule: &RuleIdentity,
        object: &LieIrrep,
    ) -> Result<SectorId, M::Error> {
        self.sector(category(), Cow::Borrowed(object))
            .map_err(|error| M::label_error(rule, object, error))
    }

    fn admit<'a, const N: usize>(
        &self,
        category: impl Fn() -> &'a LieGroup + Copy,
        _rule: &RuleIdentity,
        operation: crate::CategoryOperation,
        ids: [SectorId; N],
    ) -> Result<[LieIrrep; N], M::Error> {
        // Why not `try_map_array`: a captured failure keeps `array::map`
        // conversions out of line per element; this loop inlines them.
        let mut slots: [Option<LieIrrep>; N] = core::array::from_fn(|_| None);
        for (slot, &id) in slots.iter_mut().zip(&ids) {
            *slot = Some(crate::category_rule::member_object(self, category, id)?);
        }
        let objects = slots.map(|object| object.expect("every input was decoded"));
        let dualized = match operation {
            crate::CategoryOperation::A => ids.first(),
            crate::CategoryOperation::B => ids.get(1),
            _ => None,
        };
        if let Some(&id) = dualized {
            self.dual(category, id)?;
        }
        Ok(objects)
    }

    /// Why the key, unlike the id, is per factor: TensorKit orders a
    /// `ProductSector` by its factors' `findindex` sum, which the id's
    /// flattened graded rank does not reproduce once a factor has rank ≥ 2 or
    /// a torus charge is present. A warm call reads the interned irrep; a miss
    /// decodes the id.
    fn sector_order_key(&self, id: SectorId) -> SectorOrderKey {
        let key = self.try_sector_order_key(id);
        // Why an admitted sector always has a key: a factor's rank is at most
        // the id (its lower-ranked sub-vectors embed injectively below the
        // full vector) and admitted charges lie within `±i32::MAX`. A
        // congruence-hole id still decodes and gets its excluded label's key;
        // only an undecodable id, or a decoded charge whose position passes
        // `u64`, has none.
        key.unwrap_or_else(|| {
            panic!("Lie-group rule cannot order id {id:?}: it decodes to no label with a key")
        })
    }

    fn encode_channels(
        &self,
        category: &LieGroup,
        _rule: &RuleIdentity,
        [left, right]: [SectorId; 2],
        outcomes: impl Iterator<Item = LieIrrep>,
    ) -> Result<SectorVec, M::Error> {
        let mut channels: SectorVec = outcomes
            .map(|irrep| {
                self.sector(category, Cow::Owned(irrep))
                    .map_err(|error| M::outcome_error(left, right, error))
            })
            .collect::<Result<_, _>>()?;
        channels.sort_unstable();
        Ok(channels)
    }

    fn map_error(&self, inputs: &[SectorId], error: CategoryAdapterError<LieError>) -> M::Error {
        M::adapter_error(inputs, error, |error| self.generic_map_error(inputs, error))
    }
}

impl<M: LieAdmissionMode> AdapterAccess for Lie<M> {
    type Category = LieGroup;
    type Codec = LieCodec<M>;

    fn category(&self) -> &LieGroup {
        self.category()
    }
    fn codec(&self) -> &LieCodec<M> {
        &self.codec
    }
    fn admit_vertex_move(
        &self,
        operation: crate::CategoryOperation,
        ids: [SectorId; 3],
    ) -> Result<crate::category_rule::AdmittedObjects<LieIrrep, 3>, M::Error> {
        let objects = self
            .codec
            .admit(|| self.category(), &self.identity, operation, ids)?;
        let dualized = match operation {
            crate::CategoryOperation::A => ids.first(),
            crate::CategoryOperation::B => ids.get(1),
            _ => None,
        };
        let dual = dualized
            .map(|&id| {
                let dual_id = self.codec.dual(|| self.category(), id)?;
                self.codec.object(|| self.category(), dual_id)
            })
            .transpose()?;
        Ok((objects, dual))
    }
    fn identity(&self) -> &RuleIdentity {
        &self.identity
    }
    fn vacuum_id(&self) -> SectorId {
        SectorId::new(0)
    }
}

impl<M: 'static> crate::seal::Provider for Lie<M> {}

crate::category_rule::multiplicity_free_adapter_impls!(Lie<MultiplicityFreeFusion>, LieIrrep, f64);

/// Physical carrier basis of a multiplicity-free group: the Kronecker product
/// of its rank-one factors' SU(2) carriers in Dynkin-label order, the first
/// factor most significant, as TensorKitSectors' `ProductSector`
/// `fusiontensor` composes factors. Torus factors are one-dimensional and
/// contribute no index. Each rank-one carrier follows TensorKitSectors'
/// spin carriers: zero-based index `k` has doubled projection `dm = dj - 2k`,
/// descending in `m`. That is the index reversal of fusion-symbols'
/// ascending `GroupRepresentations::cgc`; reversing every factor reverses the
/// whole Kronecker index.
///
/// Each element is read from fusion-symbols' CGC block of the whole group
/// ([`GroupRepresentations::cgc`]), whose composite entries are the exact
/// product of the factors' entries rounded once, after symtn checks
/// admission, multiplicity and carrier indices. The block is fusion-symbols'
/// cached channel, so the first element of a channel generates and caches
/// the whole block; a failure to produce it is the rule's `CategoryFailure`.
/// A sector with a doubled spin beyond `i32` (fusion-symbols' projection
/// range) or a carrier dimension beyond `u32::MAX` (the largest axis of a
/// fusion-symbols CGC block) returns [`PhysicalBasisError::Unsupported`],
/// before any block is requested.
impl PhysicalFusionBasis for Lie<MultiplicityFreeFusion> {
    type Scalar = f64;
    type Error = PhysicalBasisError<std::convert::Infallible>;

    fn try_carrier_dimension(&self, sector: SectorId) -> Result<usize, Self::Error> {
        carrier_dimension(sector, &self.decode_sector(sector)?)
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
        let [(a, da), (b, db), (c, dc)] = [
            self.checked_carrier(left, left_basis)?,
            self.checked_carrier(right, right_basis)?,
            self.checked_carrier(coupled, coupled_basis)?,
        ];
        let block = self.category().cgc(&a, &b, &c).map_err(|error| {
            self.codec.map_error(
                &[left, right, coupled],
                CategoryAdapterError::Provider(error),
            )
        })?;
        // Both orders put the first factor most significant; descending `m`
        // per factor is the reversal of the whole ascending index.
        Ok(block.get([
            da - 1 - left_basis,
            db - 1 - right_basis,
            dc - 1 - coupled_basis,
            multiplicity,
        ]))
    }
}

impl Lie<MultiplicityFreeFusion> {
    /// The decoded irrep and carrier dimension of `sector`, after checking
    /// that `index` lies in the carrier.
    fn checked_carrier(
        &self,
        sector: SectorId,
        index: usize,
    ) -> Result<(LieIrrep, usize), PhysicalBasisError<std::convert::Infallible>> {
        let irrep = self.decode_sector(sector)?;
        let dimension = carrier_dimension(sector, &irrep)?;
        if index >= dimension {
            return Err(PhysicalBasisError::CarrierIndexOutOfBounds {
                sector,
                index,
                dimension,
            });
        }
        Ok((irrep, dimension))
    }
}

/// Product of the rank-one carrier dimensions `dj + 1`. Why per Dynkin label:
/// multiplicity-free admission leaves only rank-one simple factors (D2 as two
/// A1) and tori, so every Dynkin label is one SU(2) factor.
/// Why not up to `usize`: fusion-symbols indexes a CGC axis by `u32`, so a
/// larger carrier has no block to read.
fn carrier_dimension(
    sector: SectorId,
    irrep: &LieIrrep,
) -> Result<usize, PhysicalBasisError<std::convert::Infallible>> {
    irrep
        .dynkin()
        .try_fold(1usize, |dimension, dj| {
            let dj = i32::try_from(dj).ok()?;
            dimension.checked_mul(usize::try_from(dj).ok()?.checked_add(1)?)
        })
        .filter(|&dimension| u32::try_from(dimension).is_ok())
        .ok_or(PhysicalBasisError::Unsupported { sector })
}

impl CheckedGenericFusion for Lie<GenericFusion> {
    type Error = LieRuleError;

    fn rule_identity(&self) -> RuleIdentity {
        self.identity.clone()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        FusionStyleKind::Generic
    }
    fn braiding_style(&self) -> BraidingStyleKind {
        BraidingStyleKind::Bosonic
    }
    fn vacuum(&self) -> SectorId {
        SectorId::new(0)
    }

    fn try_dual(&self, sector: SectorId) -> Result<SectorId, Self::Error> {
        self.codec.dual(|| self.category(), sector)
    }

    fn try_fusion_channels(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        forward::fusion_channels(self, left, right)
    }

    fn try_fusion_channels_in_table(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        self.try_fusion_channels(left, right)
    }

    fn try_nsymbol(
        &self,
        left: SectorId,
        right: SectorId,
        coupled: SectorId,
    ) -> Result<usize, Self::Error> {
        forward::nsymbol(self, left, right, coupled)
    }

    fn sector_order_key(&self, sector: SectorId) -> SectorOrderKey {
        self.codec.sector_order_key(sector)
    }
}

/// Lie groups use the canonical trivial representation as their tensor unit.
impl CheckedCanonicalUnitFusionRule for Lie<GenericFusion> {}

/// The typed label is fusion-symbols' irrep of the rule's group, encoded as by
/// [`Lie::encode_irrep_with_charges`].
impl TypedSectorAdmission for Lie<GenericFusion> {
    type Sector = LieIrrep;
    type Error = LieRuleError;
    type Mode = GenericFusion;

    fn typed_rule_identity(&self) -> RuleIdentity {
        CheckedGenericFusion::rule_identity(self)
    }

    fn try_encode_label(&self, sector: &Self::Sector) -> Result<SectorId, Self::Error> {
        self.codec
            .encode_label(|| self.category(), &self.identity, sector)
    }

    fn try_decode_label(&self, sector: SectorId) -> Result<Self::Sector, Self::Error> {
        self.codec.decode_label(|| self.category(), sector)
    }

    fn try_dual_id(&self, sector: SectorId) -> Result<SectorId, Self::Error> {
        CheckedGenericFusion::try_dual(self, sector)
    }
}

/// The plain Lie inputs of [`IntoSector`], one set per admission mode: a
/// spin, Dynkin labels, Dynkin labels with torus charges, or a borrowed irrep.
macro_rules! lie_into_sector {
    ($mode:ty) => {
        impl IntoSector<Lie<$mode>, Value> for HalfInt {
            fn into_sector(
                self,
                rule: &Lie<$mode>,
            ) -> Result<LieIrrep, <$mode as LieAdmissionMode>::Error> {
                rule.irrep_from_input(
                    || vec![i64::from(self.doubled())],
                    |group| group.irrep_spin(self),
                )
            }
        }

        impl<const N: usize> IntoSector<Lie<$mode>, Value> for [i64; N] {
            fn into_sector(
                self,
                rule: &Lie<$mode>,
            ) -> Result<LieIrrep, <$mode as LieAdmissionMode>::Error> {
                rule.irrep_from_input(|| self.to_vec(), |group| group.irrep(&self))
            }
        }

        impl<const N: usize, const K: usize> IntoSector<Lie<$mode>, Value>
            for ([i64; N], [i64; K])
        {
            fn into_sector(
                self,
                rule: &Lie<$mode>,
            ) -> Result<LieIrrep, <$mode as LieAdmissionMode>::Error> {
                let (dynkin, charges) = self;
                rule.irrep_from_input(
                    || [dynkin.as_slice(), charges.as_slice()].concat(),
                    |group| group.irrep_with_charges(&dynkin, &charges),
                )
            }
        }

        impl IntoSector<Lie<$mode>, Value> for &LieIrrep {
            fn into_sector(
                self,
                _: &Lie<$mode>,
            ) -> Result<LieIrrep, <$mode as LieAdmissionMode>::Error> {
                Ok(self.clone())
            }
        }
    };
}
lie_into_sector!(MultiplicityFreeFusion);
lie_into_sector!(GenericFusion);

impl CheckedGenericRigidSymbols for Lie<GenericFusion> {
    type Scalar = f64;

    /// The provider's Weyl dimension, exact below `2^53`, rounded once above
    /// it, and [`LieRuleError::DimensionNotRepresentable`] past `f64::MAX`.
    fn try_dim_scalar(&self, sector: SectorId) -> Result<f64, Self::Error> {
        forward::dimension(self, sector, FusionCategory::dim)
    }

    fn try_sqrt_dim_scalar(&self, sector: SectorId) -> Result<f64, Self::Error> {
        forward::dimension(self, sector, FusionCategory::sqrt_dim)
    }

    fn try_inv_sqrt_dim_scalar(&self, sector: SectorId) -> Result<f64, Self::Error> {
        forward::dimension(self, sector, FusionCategory::inv_sqrt_dim)
    }

    fn try_frobenius_schur_phase_scalar(&self, sector: SectorId) -> Result<f64, Self::Error> {
        forward::frobenius_schur_phase(self, sector)
    }

    fn try_f_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
        d: SectorId,
        e: SectorId,
        f: SectorId,
    ) -> Result<GenericFArray<f64>, Self::Error> {
        forward::f_block(self, [a, b, c, d, e, f])
    }

    fn try_r_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<f64>, Self::Error> {
        forward::r_block(self, [a, b, c])
    }

    // The existing boundary accepts empty moves before the provider needs
    // dimensions or a dual object; neither must fit an additional symtn id.
    // Validate logical axes without strengthening that admission.
    fn try_a_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<f64>, Self::Error> {
        let ids = [a, b, c];
        let [a, b, c] = crate::category_rule::try_map_array(ids, |id| {
            self.codec.object(|| self.category(), id)
        })?;
        let block = self
            .category()
            .a_symbol(&a, &b, &c)
            .map_err(provider_error)?;
        let rows = self
            .category()
            .nsymbol(&a, &b, &c)
            .map_err(provider_error)? as usize;
        let cols = if rows == 0 {
            0
        } else {
            let dual_id = CheckedGenericFusion::try_dual(self, ids[0])?;
            let dual = self.codec.object(|| self.category(), dual_id)?;
            self.category()
                .nsymbol(&dual, &c, &b)
                .map_err(provider_error)? as usize
        };
        let data = forward::shaped(self, &ids, &block, [rows, cols])?.to_vec();
        Ok(GenericRMatrix::new(data, rows, cols))
    }

    fn try_b_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<f64>, Self::Error> {
        let ids = [a, b, c];
        let [a, b, c] = crate::category_rule::try_map_array(ids, |id| {
            self.codec.object(|| self.category(), id)
        })?;
        let block = self
            .category()
            .b_symbol(&a, &b, &c)
            .map_err(provider_error)?;
        let rows = self
            .category()
            .nsymbol(&a, &b, &c)
            .map_err(provider_error)? as usize;
        let cols = if rows == 0 {
            0
        } else {
            let dual_id = CheckedGenericFusion::try_dual(self, ids[1])?;
            let dual = self.codec.object(|| self.category(), dual_id)?;
            self.category()
                .nsymbol(&c, &dual, &a)
                .map_err(provider_error)? as usize
        };
        let data = forward::shaped(self, &ids, &block, [rows, cols])?.to_vec();
        Ok(GenericRMatrix::new(data, rows, cols))
    }
}

impl CheckedGenericPivotal for Lie<GenericFusion> {
    fn try_twist_scalar(&self, sector: SectorId) -> Result<f64, Self::Error> {
        forward::twist(self, sector)
    }
}

/// Rank of `parts` coordinates by total grade, then lexicographically.
/// `None` when a coordinate is unrepresentable or the rank overflows `usize`.
fn graded_lex_rank<I: Iterator<Item = Option<usize>>>(
    parts: usize,
    coordinates: impl Fn() -> I,
) -> Option<usize> {
    // One coordinate is its own rank; this keeps the binomial arithmetic off
    // every one-coordinate fusion channel.
    if parts == 1 {
        return coordinates().next()?;
    }
    let grade = coordinates().try_fold(0usize, |sum, x| sum.checked_add(x?))?;
    let mut rank = count_before_grade(grade, parts, usize::MAX).exact()?;
    let mut remaining = grade;
    for (index, coordinate) in coordinates().enumerate() {
        let coordinate = coordinate?;
        let tail = parts - 1 - index;
        rank = rank.checked_add(
            prefix_count(remaining, tail, coordinate, usize::MAX).and_then(Capped::exact)?,
        )?;
        remaining -= coordinate;
    }
    Some(rank)
}

enum Capped {
    Exact(usize),
    Exceeded,
}
impl Capped {
    fn exact(self) -> Option<usize> {
        if let Self::Exact(value) = self {
            Some(value)
        } else {
            None
        }
    }
    fn is_exceeded(&self) -> bool {
        matches!(self, Self::Exceeded)
    }
}

fn count_before_grade(grade: usize, parts: usize, cap: usize) -> Capped {
    if parts == 0 {
        // The coordinate-free label has grade zero.
        return Capped::Exact(usize::from(grade > 0));
    }
    match grade.checked_add(parts.saturating_sub(1)) {
        Some(n) => binomial(n, parts, cap),
        None => Capped::Exceeded,
    }
}

fn prefix_count(remaining: usize, tail: usize, labels_before: usize, cap: usize) -> Option<Capped> {
    if labels_before == 0 || tail == 0 {
        return Some(Capped::Exact(usize::from(labels_before > remaining)));
    }
    let upper = binomial_u128(remaining.checked_add(tail)?, tail)?;
    let lower = binomial_u128(
        remaining.checked_sub(labels_before)?.checked_add(tail)?,
        tail,
    )?;
    let difference = upper.checked_sub(lower)?;
    Some(if difference > cap as u128 {
        Capped::Exceeded
    } else {
        Capped::Exact(difference as usize)
    })
}

fn binomial(n: usize, k: usize, cap: usize) -> Capped {
    match binomial_u128(n, k) {
        Some(value) if value <= cap as u128 => Capped::Exact(value as usize),
        _ => Capped::Exceeded,
    }
}

const _: () = assert!(usize::BITS <= 64);

// Why not arbitrary precision: for a valid grade g > 0 with r parts,
// B=C(g+r-1,r)<=M. The largest prefix upper is
// U=C(g+r-1,r-1)=B*r/g<=M²<2¹²⁸ for M=usize::MAX; later states decrease.
// A count-before value overflowing u128 is therefore already greater than M.
fn binomial_u128(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut result = 1u128;
    for i in 1..=k {
        let mut numerator = (n - k + i) as u128;
        let mut denominator = i as u128;
        let divisor = gcd_u128(numerator, denominator);
        numerator /= divisor;
        denominator /= divisor;
        let divisor = gcd_u128(result, denominator);
        result /= divisor;
        denominator /= divisor;
        if denominator != 1 {
            return None;
        }
        result = result.checked_mul(numerator)?;
    }
    Some(result)
}

const fn gcd_u128(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

// Why per-test gates: a default build executes rank-one groups, U(2) and tori;
// the SU(3)+ fixtures need fusion-symbols' `lie-generated`.
#[cfg(test)]
mod tests;
