#![cfg_attr(not(test), forbid(unsafe_code))]
// Tests only: the counting allocator installed in `tests::null_space` is the
// one exemption; `forbid` could not be relaxed for it.
#![cfg_attr(test, deny(unsafe_code))]

//! MatrixAlgebraKit-style factorizations for symtn fusion tensors.
//!
//! Crate mapping onto the TensorKit ecosystem: `symtn-core` +
//! `symtn-operations` together play TensorKit.jl's role (structures and
//! symmetric execution, including the fusion-tree transforms); strided-rs and
//! tenferro play Strided.jl / TensorOperations.jl's symmetry-agnostic dense
//! role underneath; and this crate is the MatrixAlgebraKit layer applied at
//! the fusion-tensor level — blockwise factorizations over the coupled-sector
//! matricization, spectrum truncation, and the derived matrix functions.
//!
//! Every operation decomposes into three kinds of work: dense factorizations
//! and GEMM on the device boundary ([`symtn_dense::DenseExecutor`]),
//! scalar decisions over per-sector spectra on the host
//! ([`truncation`], spectrum functions), and mechanical block-data movement
//! (bond slicing, adjoints) that stays behind device-capable seams.

#[cfg(test)]
mod compose;
mod factorize;
#[cfg(test)]
#[path = "../../tests/support/generic_toy_fusion.rs"]
mod generic_toy_fusion;
mod matrix_functions;
#[cfg(test)]
mod probe;
mod results;
#[cfg(test)]
#[path = "../../tests/support/su2.rs"]
mod su2;
#[cfg(test)]
use symtn_core as sector_types;
pub mod truncation;

pub use factorize::{
    BoundDynFactor, FactorScalar, HermitianTol, SectorSpectrum, SpectrumMagnitude,
};
pub use results::{Eig, Eigh, LeftPolar, Lq, Qr, RightPolar, Svd};
pub use truncation::{
    select_truncation, Truncation, TruncationDecision, TruncationError, TruncationSpace,
    WeightedSpectrum,
};

/// The dynamic-rank entry points the `symtn` facade dispatches to. Not a
/// stable API: every item here exists because a `symtn` module or example
/// calls it, and the public API snapshot (`api/`) records the exact list.
/// The svd, qr/lq/null, eigh/eig and polar factorizations have one entry,
/// [`factor`](seam::factor), and the matrix functions (exp, inv, pinv,
/// solve) have one entry, [`matrix_function`](seam::matrix_function); each is
/// chosen by an [`op`](seam::op) value.
#[doc(hidden)]
pub mod seam {
    pub use crate::factorize::{
        admit_compact_diagonal, ascending_eigh_order, axpby_axis_by_spectrum_into,
        compact_factor_routes, coupled_sector_block_dimensions_generic_checked,
        decide_bond_truncation, diagonal_bond_data, eigh_full_regions, exp_error,
        exp_hermitian_regions, exp_hermitian_tol, exp_route, factor, factor_stack_into,
        full_factor_spaces, full_svd_spaces, in_linalg_scope, lexicographic_eig_order,
        nonfinite_factor_input, null_factor_space, op, order_eig_sector, order_eig_values,
        order_eigh_sector, order_eigh_values, pinv_cutoff, pinv_reciprocal, polar_factor_spaces,
        qr_compact_regions, rectangular_diagonal_bond_tensor, require_finite_eigh_input,
        require_finite_factor_input, scale_axis_by_spectrum_mapped, scale_rows, spectrum_bond,
        svd_compact_regions, validate_endomorphism_region_stacking, validate_hermitian_regions,
        BondTruncation, BoundDynamicTensorRef, CheckedGenericFactorPlanError, CompactFactorPlan,
        CompactFactorRoute, EigFullDyn, EigenScratch, EighFullDyn, EndomorphismFamily,
        ExecutorLease, FactorFamily, FactorMode, FactorOp, FactorOutput, FactorSource,
        FactorSpaceAuthority, MemberBlock, Solved, StackSource, SvdFactorsDyn, SvdFullFactorsDyn,
        EIGH_EIGENVALUE_CHECK, EIGH_NOT_HERMITIAN, EIG_EIGENVALUE_CHECK,
    };
    pub use crate::matrix_functions::{matrix_function, MatrixFunctionOp, MatrixFunctionSource};
    pub use crate::truncation::rescaled_power_norm;
    pub use num_traits::{Float, Zero};
}

// The unit tests drive the typed wrappers, which have no consumer outside
// them (nor does `scale_axis_by_spectrum` outside this crate), and reach the
// seam through `use crate::*`.
#[cfg(test)]
use factorize::eig_full_dyn;
#[cfg(test)]
use factorize::{
    eig_full, eig_vals, eigh_full, eigh_vals, left_null, left_null_dyn,
    left_null_dyn_checked_generic, left_polar, left_polar_dyn, lq_compact, lq_compact_dyn, lq_full,
    lq_full_dyn, qr_compact, qr_compact_dyn, qr_full, qr_full_dyn, right_null, right_null_dyn,
    right_null_dyn_checked_generic, right_polar, right_polar_dyn, scale_axis_by_spectrum,
    svd_compact, svd_compact_adjoint_factors_dyn, svd_compact_dyn, svd_full, svd_full_adjoint_dyn,
    svd_full_dyn, svd_full_dyn_checked_generic, svd_vals,
};
#[cfg(test)]
use factorize::{
    eig_full_dyn_checked_generic, eigh_full_dyn_checked_generic, left_polar_dyn_checked_generic,
    lq_compact_dyn_checked_generic, lq_full_dyn_checked_generic, qr_compact_dyn_checked_generic,
    qr_full_dyn_checked_generic, right_polar_dyn_checked_generic,
    svd_compact_factors_with_spectrum_dyn_checked_generic,
};
#[cfg(test)]
use factorize::{eigh_full_dyn, svd_compact_dyn_checked_generic};
#[cfg(test)]
use matrix_functions::{
    exp, exp_direct_into_dyn, exp_into_mf, inv, inv_direct_into_dyn, inv_into_mf, pinv,
    pinv_adjoint_parent_into_mf, pinv_direct_into_dyn, pinv_into_mf, solve_left_direct_into_dyn,
    solve_left_into_mf,
};
#[cfg(test)]
use seam::*;

#[cfg(test)]
#[path = "../../tests/support/isolation.rs"]
mod isolation;
#[cfg(test)]
mod tests;

/// The workspace tolerance rule for arithmetic test comparisons
/// (`docs/testing_numerics.md`).
#[cfg(test)]
#[path = "../../tests/support"]
mod test_numerics {
    use num_complex::{Complex32, Complex64};
    pub(crate) mod numerics;
}
