use crate::{common, numerics};

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use symtn::typed::ContractSpec;
use symtn::typed::HermitianTol;
use symtn::typed::Side;
#[cfg(feature = "cgc-gen")]
use symtn::typed::{Lq, Qr};

use crate::common::completed_transformers;
#[cfg(feature = "cgc-gen")]
use crate::common::su_irrep;
use symtn::expert::DenseBackend;

use crate::common::structure_cache_info;
#[cfg(feature = "cgc-gen")]
use crate::fixtures::codomain_axes;
#[cfg(feature = "cgc-gen")]
use crate::fixtures::domain_axes;
use symtn::sector::SectorId;
use symtn::sector::{
    BraidingStyleKind, CheckedGenericAdmissionMode, CheckedGenericFusion,
    CheckedGenericRigidSymbols, FusionStyleKind, GenericFArray, GenericRMatrix, RuleIdentity,
    SectorVec, TypedSectorAdmission,
};
use symtn::typed::__network::NetworkReuseClass;
use symtn::typed::CheckedGenericStructureError;
#[cfg(feature = "cgc-gen")]
use symtn::typed::TypedTensorConstructionDispatch;
use symtn::typed::{
    CheckedGenericTensorProductError, Eig, Eigh, GradedSpace, LeftPolar, RightPolar, Svd,
    TensorMap, Truncation,
};
use symtn::typed::{Complex32, Complex64, GenericTensorError, Runtime, SectorSpectrum};
use symtn_dense::{
    DefaultDenseExecutor, DenseDotConfig, DenseError, DenseExecutor, DenseFactorization,
    DenseGemmBatchJob, DenseRead, DenseScalar, DenseTensor, DenseWrite, FactorDest, FactorFailure,
    MatrixOp,
};

use crate::fixtures::{cache_exclusive, cache_shared};

use crate::isolation::run_isolated_or_return;

/// `terms` of the tolerance rule for a product of endomorphisms: an
/// endomorphism payload holds `sum_c n_c^2` entries, so its square root
/// bounds every coupled block's contracted length `n_c`.
#[cfg(feature = "cgc-gen")]
fn endomorphism_terms(payload_len: usize) -> usize {
    (payload_len as f64).sqrt().ceil() as usize
}

#[cfg(feature = "cgc-gen")]
trait SunEigInput: symtn::typed::AdvancedLinalgScalar<Eig = Complex64> + fmt::Debug {
    fn to_complex(
        engine: &mut dyn Engine,
        source: &TensorMap<symtn::sector::LieGroupFusionRule, Self>,
    ) -> TensorMap<symtn::sector::LieGroupFusionRule, Complex64>;
}

#[cfg(feature = "cgc-gen")]
impl SunEigInput for f64 {
    fn to_complex(
        engine: &mut dyn Engine,
        source: &TensorMap<symtn::sector::LieGroupFusionRule, Self>,
    ) -> TensorMap<symtn::sector::LieGroupFusionRule, Complex64> {
        source.convert::<Complex64>(engine).unwrap()
    }
}

#[cfg(feature = "cgc-gen")]
impl SunEigInput for Complex64 {
    fn to_complex(
        _engine: &mut dyn Engine,
        source: &TensorMap<symtn::sector::LieGroupFusionRule, Self>,
    ) -> TensorMap<symtn::sector::LieGroupFusionRule, Complex64> {
        source.clone()
    }
}

include!("../common/checked_only_toy.rs");

include!("../common/spy_executor.rs");

// ---------------------------------------------------------------------------
// Lazy-adjoint reads through FusionOperand + the shared strided owner,
// and checked `tr` collapsed onto `weighted_trace`.
// ---------------------------------------------------------------------------

fn lazy_oracle_value(
    trees: &symtn::typed::BlockFusionTrees<Label>,
    indices: &[usize],
) -> Complex64 {
    let tree = (format!("{trees:?}").bytes().fold(0u32, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u32)
    }) % 97) as f64;
    let mut re = tree;
    let mut im = -0.5 * tree + 0.25;
    for (axis, &index) in indices.iter().enumerate() {
        re += (index as f64 + 1.0) * (axis as f64 + 1.0);
        im += (index as f64 + 1.0) * (axis as f64 + 1.0) * (axis as f64 + 1.0) * 0.5;
    }
    Complex64::new(re, im)
}

fn lazy_close_c64(a: Complex64, b: Complex64) -> bool {
    (a - b).norm() <= 1e-12 * (1.0 + b.norm())
}

fn lazy_close_f64(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

mod construction;
mod eig;
mod matrix_fn;
mod nonfinite;
mod null_polar;
mod pinv;
mod qr_lq;
mod reductions;
mod svd;
mod transforms;
mod transforms_into;
