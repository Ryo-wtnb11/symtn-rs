//! AnyonWiki table fixtures, admitted through the one table path:
//! `CategoryRule<TableCategory, EnumeratedCodec<_>>`.
#![allow(dead_code)]

use std::sync::OnceLock;

use crate::sector_types::{
    CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, SectorCodec, SectorId,
};
pub use crate::sector_types::{TableCategory, TableObject};

pub type TableCategoryRule =
    CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;

pub fn table_rule(category: TableCategory) -> TableCategoryRule {
    CategoryRule::try_new(category, EnumeratedCodec::new()).unwrap()
}

pub fn table_fibonacci() -> TableCategoryRule {
    table_rule(TableCategory::fibonacci())
}

pub fn table_ising() -> TableCategoryRule {
    table_rule(TableCategory::ising())
}

pub fn table_by_uuid(uuid: &str) -> TableCategoryRule {
    table_rule(TableCategory::by_uuid(uuid).unwrap())
}

/// The object with one-based AnyonWiki label `label` of `rule`'s table: the
/// enumerated codec's id is the zero-based table position.
pub fn table_object(rule: &TableCategoryRule, label: u16) -> TableObject {
    rule.decode_sector(SectorId::new(usize::from(label) - 1))
        .unwrap()
}

/// The one-based AnyonWiki label of `object` in `rule`'s table.
pub fn table_label(rule: &TableCategoryRule, object: &TableObject) -> u16 {
    u16::try_from(rule.encode_sector(object).unwrap().id() + 1).unwrap()
}

/// Fibonacci's object `label`: `1` = 𝟙, `2` = τ.
pub fn fib_object(label: u16) -> TableObject {
    static FIB: OnceLock<TableCategoryRule> = OnceLock::new();
    table_object(FIB.get_or_init(table_fibonacci), label)
}

/// Fibonacci's label of `object`.
pub fn fib_label(object: &TableObject) -> u16 {
    static FIB: OnceLock<TableCategoryRule> = OnceLock::new();
    table_label(FIB.get_or_init(table_fibonacci), object)
}

/// Ising's object `label`: `1` = 𝟙, `2` = ψ, `3` = σ.
pub fn ising_object(label: u16) -> TableObject {
    static ISING: OnceLock<TableCategoryRule> = OnceLock::new();
    table_object(ISING.get_or_init(table_ising), label)
}
