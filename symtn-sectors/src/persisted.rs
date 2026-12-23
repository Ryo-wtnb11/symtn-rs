//! Rule keys and sector-label bytes of the built-in rules' persistence format.
//!
//! The byte layout is specified in `docs/persistence.md`. Every number written
//! comes from a public semantic accessor (a charge, a modulus, Dynkin labels,
//! a root datum) and is read back through the public constructor, so no
//! `SectorId`, enumeration index, discriminant or hash input reaches a file.

use core::fmt;

use fusion_symbols::{
    fermion::FermionParityIrrep,
    finite::ZNIrrep,
    lie::{CU1Irrep, GroupId, HalfInt, LieIrrep, RootSystem, U1Irrep},
};

use crate::product_rule::{CatErr, CatObj, ProductCategory};
use crate::CategoryProvider;
use crate::{
    CU1FusionRule, FermionParityFusionRule, LieGroupFusionRule, MultiplicityFreeAdmissionMode,
    ProductAdmission, ProductFusionRule, ProductSector, TrivialFusionRule, TrivialIrrep,
    TypedSectorAdmission, U1FusionRule, ZNFusionRule,
};

mod sealed {
    pub trait Sealed {}
}

const TAG_TRIVIAL: u8 = 1;
const TAG_U1: u8 = 2;
const TAG_ZN: u8 = 3;
const TAG_FERMION_PARITY: u8 = 4;
const TAG_CU1: u8 = 5;
const TAG_LIE: u8 = 6;
const TAG_PRODUCT: u8 = 7;

/// The gauge of the F- and R-symbol values a family's reduced blocks are
/// relative to. A family bumps its own value only when a dependency upgrade
/// changes one of its F or R values; readers reject values they do not
/// implement.
const CONVENTION: u8 = 1;

/// Largest Dynkin-plus-charge coordinate count of a persisted Lie group.
///
/// Why a bound: decoding a group with lattice entries builds its dense square
/// basis, so an untrusted coordinate count must not size that allocation.
const MAX_LIE_COORDINATES: usize = 1024;

/// Failure of the built-in persistence codec.
///
/// Reported through `EncodeError::Codec` and `DecodeError::Codec` of the
/// typed `to_bytes` / `from_bytes` methods.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PersistedRuleError {
    /// The rule key does not start with the built-in prefix: the file was
    /// written with another codec.
    NotBuiltin,
    /// The key names another rule family than the requested type.
    RuleMismatch {
        /// Tag of the requested rule type.
        expected: u8,
        /// Tag stored in the key.
        actual: u8,
    },
    /// The key's gauge convention is not implemented by this build.
    UnknownConvention {
        /// Tag of the rule family.
        tag: u8,
        /// Convention stored in the key.
        actual: u8,
    },
    /// The rule key is truncated, has trailing bytes, or holds invalid
    /// parameters.
    MalformedKey(&'static str),
    /// A sector label has the wrong length or names no sector of the rule.
    MalformedLabel(&'static str),
    /// The rule constructor rejected the stored parameters.
    Unbuildable(String),
    /// The rule or label has no built-in encoding.
    Unrepresentable(&'static str),
}

impl fmt::Display for PersistedRuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBuiltin => f.write_str("rule key is not a built-in rule key"),
            Self::RuleMismatch { expected, actual } => write!(
                f,
                "rule key has rule tag {actual}, the requested rule type has tag {expected}"
            ),
            Self::UnknownConvention { tag, actual } => write!(
                f,
                "rule tag {tag} has gauge convention {actual}, which this build does not implement"
            ),
            Self::MalformedKey(reason) => write!(f, "malformed rule key: {reason}"),
            Self::MalformedLabel(reason) => write!(f, "malformed sector label: {reason}"),
            Self::Unbuildable(reason) => write!(f, "rule cannot be built: {reason}"),
            Self::Unrepresentable(reason) => write!(f, "no built-in encoding: {reason}"),
        }
    }
}

impl std::error::Error for PersistedRuleError {}

/// A built-in rule that the typed `to_bytes` / `from_bytes` methods persist
/// without a user codec.
///
/// Implemented for [`TrivialFusionRule`], [`U1FusionRule`], [`ZNFusionRule`],
/// [`FermionParityFusionRule`], [`CU1FusionRule`], [`LieGroupFusionRule`] in
/// both admission modes, and [`ProductFusionRule`] of persisted factors under
/// any product codec. Sealed. The byte layout is in `docs/persistence.md`.
pub trait PersistedRule: TypedSectorAdmission + Sized + sealed::Sealed {
    /// Appends this rule's key node.
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError>;

    /// Reads one key node from the front of `input` and builds the rule.
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError>;

    /// The byte length of every label of this rule.
    fn label_len(&self) -> usize;

    /// Appends the bytes of `label`.
    fn write_label(
        &self,
        label: &Self::Sector,
        out: &mut Vec<u8>,
    ) -> Result<(), PersistedRuleError>;

    /// Reads a label from exactly `bytes`.
    fn read_label(&self, bytes: &[u8]) -> Result<Self::Sector, PersistedRuleError>;
}

fn take<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8], PersistedRuleError> {
    let (head, tail) = input
        .split_at_checked(len)
        .ok_or(PersistedRuleError::MalformedKey("truncated rule key"))?;
    *input = tail;
    Ok(head)
}

fn take_array<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], PersistedRuleError> {
    let mut bytes = [0; N];
    bytes.copy_from_slice(take(input, N)?);
    Ok(bytes)
}

fn take_u8(input: &mut &[u8]) -> Result<u8, PersistedRuleError> {
    Ok(take_array::<1>(input)?[0])
}

fn take_u32(input: &mut &[u8]) -> Result<u32, PersistedRuleError> {
    take_array(input).map(u32::from_le_bytes)
}

fn take_i64(input: &mut &[u8]) -> Result<i64, PersistedRuleError> {
    take_array(input).map(i64::from_le_bytes)
}

fn put_u32(out: &mut Vec<u8>, value: usize) -> Result<(), PersistedRuleError> {
    let value = u32::try_from(value)
        .map_err(|_| PersistedRuleError::Unrepresentable("count exceeds u32"))?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Reads and checks a leaf's tag and convention.
fn read_leaf_header(input: &mut &[u8], tag: u8) -> Result<(), PersistedRuleError> {
    let actual = take_u8(input)?;
    if actual != tag {
        return Err(PersistedRuleError::RuleMismatch {
            expected: tag,
            actual,
        });
    }
    let convention = take_u8(input)?;
    if convention != CONVENTION {
        return Err(PersistedRuleError::UnknownConvention {
            tag,
            actual: convention,
        });
    }
    Ok(())
}

/// `bytes` as a fixed-width label.
fn label_array<const N: usize>(bytes: &[u8]) -> Result<[u8; N], PersistedRuleError> {
    bytes
        .try_into()
        .map_err(|_| PersistedRuleError::MalformedLabel("label has the wrong length"))
}

fn unbuildable(error: impl fmt::Display) -> PersistedRuleError {
    PersistedRuleError::Unbuildable(error.to_string())
}

impl sealed::Sealed for TrivialFusionRule {}
impl PersistedRule for TrivialFusionRule {
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&[TAG_TRIVIAL, CONVENTION]);
        Ok(())
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        read_leaf_header(input, TAG_TRIVIAL)?;
        Ok(Self)
    }
    fn label_len(&self) -> usize {
        0
    }
    fn write_label(&self, _: &TrivialIrrep, _: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        Ok(())
    }
    fn read_label(&self, bytes: &[u8]) -> Result<TrivialIrrep, PersistedRuleError> {
        label_array::<0>(bytes)?;
        Ok(TrivialIrrep)
    }
}

impl sealed::Sealed for U1FusionRule {}
impl PersistedRule for U1FusionRule {
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&[TAG_U1, CONVENTION]);
        Ok(())
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        read_leaf_header(input, TAG_U1)?;
        Ok(Self)
    }
    fn label_len(&self) -> usize {
        4
    }
    fn write_label(&self, label: &U1Irrep, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&label.charge().to_le_bytes());
        Ok(())
    }
    fn read_label(&self, bytes: &[u8]) -> Result<U1Irrep, PersistedRuleError> {
        U1Irrep::new(i32::from_le_bytes(label_array(bytes)?))
            .map_err(|_| PersistedRuleError::MalformedLabel("U(1) charge out of range"))
    }
}

impl sealed::Sealed for ZNFusionRule {}
impl PersistedRule for ZNFusionRule {
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&[TAG_ZN, CONVENTION]);
        out.extend_from_slice(&self.category().modulus().to_le_bytes());
        Ok(())
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        read_leaf_header(input, TAG_ZN)?;
        Self::new(take_u32(input)?).map_err(unbuildable)
    }
    fn label_len(&self) -> usize {
        4
    }
    fn write_label(&self, label: &ZNIrrep, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&label.charge().to_le_bytes());
        Ok(())
    }
    fn read_label(&self, bytes: &[u8]) -> Result<ZNIrrep, PersistedRuleError> {
        let charge = u32::from_le_bytes(label_array(bytes)?);
        let modulus = self.category().modulus();
        // Why explicit: `ZNIrrep::new` reduces the charge, which would give
        // one label two encodings.
        if charge >= modulus {
            return Err(PersistedRuleError::MalformedLabel(
                "Z_N charge is not below the modulus",
            ));
        }
        ZNIrrep::new(i64::from(charge), modulus)
            .map_err(|_| PersistedRuleError::MalformedLabel("Z_N label"))
    }
}

impl sealed::Sealed for FermionParityFusionRule {}
impl PersistedRule for FermionParityFusionRule {
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&[TAG_FERMION_PARITY, CONVENTION]);
        Ok(())
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        read_leaf_header(input, TAG_FERMION_PARITY)?;
        Ok(Self)
    }
    fn label_len(&self) -> usize {
        1
    }
    fn write_label(
        &self,
        label: &FermionParityIrrep,
        out: &mut Vec<u8>,
    ) -> Result<(), PersistedRuleError> {
        out.push(u8::from(label.is_odd()));
        Ok(())
    }
    fn read_label(&self, bytes: &[u8]) -> Result<FermionParityIrrep, PersistedRuleError> {
        match label_array::<1>(bytes)? {
            [0] => Ok(FermionParityIrrep::EVEN),
            [1] => Ok(FermionParityIrrep::ODD),
            _ => Err(PersistedRuleError::MalformedLabel(
                "fermion parity is not 0 or 1",
            )),
        }
    }
}

impl sealed::Sealed for CU1FusionRule {}
impl PersistedRule for CU1FusionRule {
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&[TAG_CU1, CONVENTION]);
        Ok(())
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        read_leaf_header(input, TAG_CU1)?;
        Ok(Self)
    }
    fn label_len(&self) -> usize {
        5
    }
    fn write_label(&self, label: &CU1Irrep, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.extend_from_slice(&label.charge().doubled().to_le_bytes());
        out.push(label.s());
        Ok(())
    }
    fn read_label(&self, bytes: &[u8]) -> Result<CU1Irrep, PersistedRuleError> {
        let [q0, q1, q2, q3, s] = label_array(bytes)?;
        CU1Irrep::new(
            HalfInt::from_doubled(u32::from_le_bytes([q0, q1, q2, q3])),
            s,
        )
        .map_err(|_| PersistedRuleError::MalformedLabel("CU(1) charge and s disagree"))
    }
}

/// Family byte and rank of a root system. Why a `match`, not a discriminant:
/// the byte is the format's, and `RootSystem` is `#[non_exhaustive]`.
fn root_code(root: RootSystem) -> Result<(u8, usize), PersistedRuleError> {
    Ok(match root {
        RootSystem::A(r) => (1, r),
        RootSystem::B(r) => (2, r),
        RootSystem::C(r) => (3, r),
        RootSystem::D(r) => (4, r),
        RootSystem::G2 => (5, 2),
        RootSystem::F4 => (6, 4),
        RootSystem::E6 => (7, 6),
        RootSystem::E7 => (8, 7),
        RootSystem::E8 => (9, 8),
        _ => {
            return Err(PersistedRuleError::Unrepresentable(
                "root system without a family byte",
            ))
        }
    })
}

fn root_from_code(family: u8, rank: usize) -> Result<RootSystem, PersistedRuleError> {
    let exceptional = |root: RootSystem| {
        if root.rank() == rank {
            Ok(root)
        } else {
            Err(PersistedRuleError::MalformedKey(
                "exceptional root system with another rank",
            ))
        }
    };
    match family {
        1 => Ok(RootSystem::A(rank)),
        2 => Ok(RootSystem::B(rank)),
        3 => Ok(RootSystem::C(rank)),
        4 => Ok(RootSystem::D(rank)),
        5 => exceptional(RootSystem::G2),
        6 => exceptional(RootSystem::F4),
        7 => exceptional(RootSystem::E6),
        8 => exceptional(RootSystem::E7),
        9 => exceptional(RootSystem::E8),
        _ => Err(PersistedRuleError::MalformedKey(
            "unknown root-system family",
        )),
    }
}

fn write_group(group: &GroupId, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
    let n = group.semisimple_rank() + group.torus_rank();
    if n > MAX_LIE_COORDINATES {
        return Err(PersistedRuleError::Unrepresentable(
            "Lie group exceeds 1024 coordinates",
        ));
    }
    put_u32(out, group.root_systems().len())?;
    for &root in group.root_systems() {
        let (family, rank) = root_code(root)?;
        out.push(family);
        put_u32(out, rank)?;
    }
    put_u32(out, group.torus_rank())?;
    let entries: Vec<(usize, usize, i64)> = group
        .character_lattice()
        .into_iter()
        .enumerate()
        .flat_map(|(i, row)| row.into_iter().enumerate().map(move |(j, v)| (i, j, v)))
        .filter(|&(i, j, v)| v != i64::from(i == j))
        .collect();
    put_u32(out, entries.len())?;
    for (row, col, value) in entries {
        put_u32(out, row)?;
        put_u32(out, col)?;
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn read_group(input: &mut &[u8]) -> Result<GroupId, PersistedRuleError> {
    let overflow = PersistedRuleError::MalformedKey("Lie group exceeds 1024 coordinates");
    let mut roots = Vec::new();
    let mut n = 0usize;
    for _ in 0..take_u32(input)? {
        let family = take_u8(input)?;
        let rank = take_u32(input)? as usize;
        roots.push(root_from_code(family, rank)?);
        n = n.saturating_add(rank);
        if n > MAX_LIE_COORDINATES {
            return Err(overflow);
        }
    }
    let torus = take_u32(input)? as usize;
    n = n.saturating_add(torus);
    if n > MAX_LIE_COORDINATES {
        return Err(overflow);
    }
    let count = take_u32(input)?;
    if count == 0 {
        return GroupId::cover(&roots, torus).map_err(unbuildable);
    }
    let mut basis: Vec<Vec<i64>> = (0..n)
        .map(|i| (0..n).map(|j| i64::from(i == j)).collect())
        .collect();
    for _ in 0..count {
        let row = take_u32(input)? as usize;
        let col = take_u32(input)? as usize;
        let value = take_i64(input)?;
        *basis.get_mut(row).and_then(|row| row.get_mut(col)).ok_or(
            PersistedRuleError::MalformedKey("lattice entry outside the group's coordinates"),
        )? = value;
    }
    GroupId::new(&roots, torus, &basis).map_err(unbuildable)
}

macro_rules! persisted_lie_rule {
    ($rule:ty, $constructor:ident) => {
        impl sealed::Sealed for $rule {}
        impl PersistedRule for $rule {
            fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
                out.extend_from_slice(&[TAG_LIE, CONVENTION]);
                write_group(self.group_id(), out)
            }
            fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
                read_leaf_header(input, TAG_LIE)?;
                Self::$constructor(read_group(input)?).map_err(unbuildable)
            }
            fn label_len(&self) -> usize {
                8 * (self.group_id().semisimple_rank() + self.group_id().torus_rank())
            }
            fn write_label(
                &self,
                label: &LieIrrep,
                out: &mut Vec<u8>,
            ) -> Result<(), PersistedRuleError> {
                let group = self.group_id();
                if label.dynkin().len() != group.semisimple_rank()
                    || label.charges().len() != group.torus_rank()
                {
                    return Err(PersistedRuleError::Unrepresentable(
                        "label of another group",
                    ));
                }
                for value in label.dynkin().chain(label.charges()) {
                    out.extend_from_slice(&value.to_le_bytes());
                }
                Ok(())
            }
            fn read_label(&self, bytes: &[u8]) -> Result<LieIrrep, PersistedRuleError> {
                if bytes.len() != self.label_len() {
                    return Err(PersistedRuleError::MalformedLabel(
                        "label has the wrong length",
                    ));
                }
                let mut values = bytes
                    .chunks_exact(8)
                    .map(|chunk| {
                        let mut value = [0; 8];
                        value.copy_from_slice(chunk);
                        i64::from_le_bytes(value)
                    })
                    .collect::<Vec<_>>();
                let charges = values.split_off(self.group_id().semisimple_rank());
                self.category()
                    .irrep_with_charges(&values, &charges)
                    .map_err(|_| {
                        PersistedRuleError::MalformedLabel("label not admitted by the group")
                    })
            }
        }
    };
}

persisted_lie_rule!(LieGroupFusionRule, generic);
persisted_lie_rule!(
    LieGroupFusionRule<MultiplicityFreeAdmissionMode>,
    multiplicity_free
);

impl<L, R, P> sealed::Sealed for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
{
}

impl<L, R, P> PersistedRule for ProductFusionRule<L, R, P>
where
    L: PersistedRule + CategoryProvider,
    R: PersistedRule + CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: fusion_symbols::category::FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    fn write_key(&self, out: &mut Vec<u8>) -> Result<(), PersistedRuleError> {
        out.push(TAG_PRODUCT);
        self.left_rule().write_key(out)?;
        self.right_rule().write_key(out)
    }
    fn read_key(input: &mut &[u8]) -> Result<Self, PersistedRuleError> {
        let actual = take_u8(input)?;
        if actual != TAG_PRODUCT {
            return Err(PersistedRuleError::RuleMismatch {
                expected: TAG_PRODUCT,
                actual,
            });
        }
        let left = L::read_key(input)?;
        let right = R::read_key(input)?;
        Self::under_codec(left, right).map_err(unbuildable)
    }
    fn label_len(&self) -> usize {
        self.left_rule().label_len() + self.right_rule().label_len()
    }
    fn write_label(
        &self,
        label: &ProductSector<L::Sector, R::Sector>,
        out: &mut Vec<u8>,
    ) -> Result<(), PersistedRuleError> {
        self.left_rule().write_label(label.left(), out)?;
        self.right_rule().write_label(label.right(), out)
    }
    fn read_label(
        &self,
        bytes: &[u8],
    ) -> Result<ProductSector<L::Sector, R::Sector>, PersistedRuleError> {
        let (left, right) = bytes.split_at_checked(self.left_rule().label_len()).ok_or(
            PersistedRuleError::MalformedLabel("label has the wrong length"),
        )?;
        Ok(ProductSector::new(
            self.left_rule().read_label(left)?,
            self.right_rule().read_label(right)?,
        ))
    }
}
