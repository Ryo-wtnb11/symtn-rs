//! Sector-id shorthands for the built-in irreps, shared by the
//! `symtn-sectors` integration tests and the `symtn-core` in-crate tests.
//!
//! Included with `#[path = ".../tests/support/sector_ids.rs"] mod sector_ids;`.

#![allow(dead_code)]

use symtn_sectors::{FermionParityIrrep, SectorId, U1Irrep};

/// A sector id by its raw index.
pub fn s(id: usize) -> SectorId {
    SectorId::new(id)
}

pub fn u1(charge: i32) -> SectorId {
    SectorId::from(U1Irrep::new(charge).unwrap())
}

/// A U(1) sector id outside the codec's range.
pub fn excluded_u1_id() -> SectorId {
    SectorId::new(u32::MAX as usize)
}

pub fn z2_even() -> SectorId {
    SectorId::from(FermionParityIrrep::EVEN)
}

pub fn z2_odd() -> SectorId {
    SectorId::from(FermionParityIrrep::ODD)
}

pub fn su2(twice_spin: usize) -> SectorId {
    SectorId::new(twice_spin)
}
