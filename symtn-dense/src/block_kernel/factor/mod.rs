//! The native provider's factorizations of independent blocks (compact and
//! full SVD, compact and full QR, the QR null basis, LQ, Hermitian and
//! general eigendecomposition and their values-only forms): tlinalg calls per
//! block, the blocks spread over the lane driver's lanes on the caller's
//! engine.
//!
//! Each block reaches tlinalg exactly as tenferro's per-matrix entry
//! (`svd_read`, `svd_full_read`, `qr_read`, `eigh_read`, `eigvalsh_read`,
//! `svdvals_read`, `eig_read`, `eigvals`) does (same provider, same validation, same error
//! values, and for `eig` tenferro's eigenvector normalization), but on its
//! lane's child token limited to the block's placed width instead of the
//! whole engine, so a block's colmat width is the engine's decision within
//! that offer.
//!
//! The owned batch ([`factorize`]) returns each factor as a fresh `Vec` from
//! the provider's `Vec` entry: its length is the factor's logical size and it
//! carries no recycled-buffer history (its capacity is the provider's
//! reservation, not necessarily the length). The destination batch
//! ([`factorize_into`], compact QR, LQ, full QR, the QR null basis, compact
//! and full SVD, Hermitian eigh, the values-only SVD and eigh, the polar
//! decompositions, the exponentials, the inverse and the left solve) writes
//! each block's factors into its caller-owned destination through the
//! provider's initialized-destination entry (`*_into_init`), with one
//! workspace and one typed scratch per lane, sized before the lane's first
//! block from that lane's blocks and child context and dropped when the lane
//! finishes; a tall full QR or null basis goes through tlinalg's compact
//! Householder kernel, whose own workspace is still allocated per block. A
//! polar job composes the provider's SVD with two products on the lane's
//! context, a Hermitian exponential job the provider's eigh with one, their
//! geometry plans resolved before the lanes; these also keep the spectrum
//! they consume in a separate real scratch of the lane. SVD and eigh write
//! their real spectra straight into the destination. An inverse job writes
//! the identity into its destination and runs the provider's LU solve there
//! in place, as tenferro's `solve_read_into` does from a copied right-hand
//! side; a solve job passes its input as that right-hand side. A general
//! exponential job composes the same solve with products ([`pade`]).
//!
//! A destination batch's input with a batch axis is cut along it into pieces,
//! each a block of its own, when the driver runs the batch on more than one
//! lane (`driver::cuts`); its one outcome is its lowest failing piece's. An
//! owned input is not: its factors are one fresh `Vec` per output, so pieces
//! would have to be copied together.
//!
//! A single-matrix block's lane model is its provider's own width decision
//! ([`grant`]) over its serial time. A composite job (polar,
//! exponential) is priced per sequential stage
//! ([`FactorInto::stage_works`]): its factorization at the work model's rate
//! with [`grant`] on that factorization's own estimates, and each product at
//! tcontract's GEMM rate with `gemm::grant` on the plan the batch resolved;
//! its serial time is the stages' sum and its time on a lane the sum of each
//! stage's time at its own width. The smaller serial passes (scaling, the
//! finite check, the Hermitian projection) are not priced.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use num_complex::{Complex32, Complex64};
use strided_view::{RawStridedMut, RawStridedRef};
use tcontract_exec::{Exec, WorkModel};
use tenferro_cpu::{threadteam, with_cpu_engine, CpuEngine};
use tenferro_tensor::{ShapeVec, StrideVec, Tensor, TensorScalar};

use super::driver::{self, BlockOp, Entry, LaneMembers, OpKind};
use super::gemm::{self, ErasedPlan, Geometry};
use crate::cost::{self, Grant, STAGES};
use crate::factor_dest::{
    adjoint_items, compact_mut, copytri_items, map_transposed_items, polar_direction,
    project_hermitian_items, scale_exp_factor, scale_polar_factor, Element, Extra, FactorSink,
};
use crate::factor_gauge::{self, GaugeScalar, Sweep};
use crate::lanes::{self, GrantKey, LaneTables};
use crate::layout::strides_to_isize;
use crate::tenferro_adapter::{
    tenferro_error, tenferro_solve_error, tenferro_view, NOT_A_CPU_ENGINE,
};
use crate::{
    DenseError, DenseGemmBatchJob, DenseRead, DenseTensor, DenseView, DenseWrite, FactorDest,
    FactorFailure, FactorPlacement, MatrixOp,
};
use tlinalg::householder::{self, ReflectorShape};

mod cut;
mod into;
mod lane;
mod model;
mod ops;
mod owned;
/// Test-only observation of the destination batch's allocation owners: each
/// lane's buffer setup and each block's solve (provider call included), and
/// apart from the solve the allocations of a job's dependency products,
/// measured on the thread that runs them and kept by input payload address.
#[cfg(test)]
pub(crate) mod owners;
mod pade;
mod provider;
mod scalar;

pub(crate) use into::*;
pub(crate) use lane::*;
pub(crate) use model::*;
pub(crate) use ops::*;
pub(crate) use owned::*;
#[cfg(feature = "cuda")]
pub(crate) use pade::scale_for_exp;
#[cfg(feature = "cuda")]
pub use pade::PADE13_B;
pub(super) use provider::*;
pub(crate) use scalar::*;

#[cfg(test)]
mod tests;
