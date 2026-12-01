//! AnyonWiki table fixtures: the rules of `table_rules.rs`, and objects by
//! their one-based AnyonWiki label. Labels are read from fusion-symbols'
//! enumeration, not from the rule's codec, which tests compare against them.
#![allow(dead_code)]

use std::sync::OnceLock;

use fusion_symbols::category::FusionCategory;

pub use crate::sector_types::TableObject;

#[path = "table_rules.rs"]
mod rules;
pub use rules::*;

/// The object with one-based AnyonWiki label `label` of `rule`'s table.
pub fn table_object(rule: &TableCategoryRule, label: u16) -> TableObject {
    rule.category().object_at(u64::from(label) - 1).unwrap()
}

/// The one-based AnyonWiki label of `object` in `rule`'s table.
pub fn table_label(rule: &TableCategoryRule, object: &TableObject) -> u16 {
    u16::try_from(rule.category().object_index(object).unwrap() + 1).unwrap()
}

fn fibonacci() -> &'static TableCategory {
    static FIB: OnceLock<TableCategory> = OnceLock::new();
    FIB.get_or_init(TableCategory::fibonacci)
}

/// Fibonacci's object `label`: `1` = 𝟙, `2` = τ.
pub fn fib_object(label: u16) -> TableObject {
    fibonacci().object_at(u64::from(label) - 1).unwrap()
}

/// Fibonacci's label of `object`.
pub fn fib_label(object: &TableObject) -> u16 {
    u16::try_from(fibonacci().object_index(object).unwrap() + 1).unwrap()
}

/// Ising's object `label`: `1` = 𝟙, `2` = ψ, `3` = σ.
pub fn ising_object(label: u16) -> TableObject {
    static ISING: OnceLock<TableCategory> = OnceLock::new();
    ISING
        .get_or_init(TableCategory::ising)
        .object_at(u64::from(label) - 1)
        .unwrap()
}
