//! AnyonWiki table fixtures, admitted through the one table path:
//! `CategoryRule<TableCategory, EnumeratedCodec<_>>`.
#![allow(dead_code)]

pub use crate::sector_types::TableCategory;
use crate::sector_types::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode};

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
