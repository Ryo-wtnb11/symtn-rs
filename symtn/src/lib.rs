#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Public facade for symtn.
//!
//! # Execution model
//!
//! A [`typed::TensorMap`] is a block-sparse symmetric tensor map stored as
//! TensorKit-equivalent reduced blocks indexed by fusion trees (one coupled
//! sector per block, column-major dense storage inside). Every op is dispatched
//! through the symmetry **rule provider** owned by its
//! [`typed::GradedSpace`]s. The provider, scalar and storage are concrete type
//! parameters, while tensor rank and sector content remain runtime values. A
//! category defined outside this workspace enters as a `fusion_symbols`
//! category under [`sector::CategoryRule`] and therefore uses the same ordinary
//! tensor API as the built-in U(1), Z2, fZ2, SU(2), and product providers when
//! its admission satisfies the operation's capability bounds; those bounds,
//! the sealed provider traits generic code names, are in [`sector`].
//!
//! **Execution.** Every numerical operation takes the caller's execution
//! context as its first argument ([`typed::ExecContext`]): an engine
//! ([`typed::Engine`]), a [`typed::CpuEngine`] (serial, or over a
//! [`typed::Pool`] of threads) for Host tensors. The caller owns the engine; symtn stores none.
//! Eager Host contractions and tree transforms keep their
//! execution scratch in the caller's CPU engine between calls ([`scratch`]).
//! The dense provider is Tenferro's faer-backed CPU stack
//! (`cpu-faer`). A [`typed::Runtime`] holds prepared structural state only:
//! the per-rule contraction/tree-transform contexts and reusable scratch.
//! `symtn-network` keeps its contraction plans in one process-wide store and
//! the idle step results of a network call in the engine that ran it.
//!
//! **Parallelism.** One engine runs one operation at a time; to run
//! operations concurrently, hold one engine per thread and share the
//! tensors and the `Runtime`. Pool checkout and return and plan-cache and
//! structural-store access still synchronize briefly. A device operation
//! borrows the caller's CUDA engine, which owns its stream and allocation
//! domain; symtn takes no device lock and sets no process-wide device
//! configuration, and an operand of another engine is refused before any
//! work. No general lock-free, overlap, or outer-thread scaling guarantee is
//! made. See
//! `docs/backend_policy.md` for the ownership and synchronization model.
//!
//! # Modules
//!
//! Every public item has exactly one path:
//!
//! - [`typed`]: the tensor API — [`typed::Runtime`], [`typed::GradedSpace`],
//!   [`typed::TensorMap`], their options, results and errors, and
//!   [`typed::TensorRule`], the bound generic code over the rule names;
//! - [`sector`]: the symmetry contract — the built-in fusion rules and their
//!   labels, category adapters and codecs, and the sealed capability bounds
//!   used by generic tensor code;
//! - [`expert`]: storage, block views and transfer observability;
//! - feature `autodiff`: [`typed`] gains `AdRuntime`, `AdSession`, `Tracked`
//!   and `AdScalar`, gradients of tracked tensors in TensorKit's
//!   dimension-weighted inner product, which differentiate again for higher
//!   derivatives;
//! - `krylov` (feature `krylov`): the [krylov](https://docs.rs/krylov)
//!   crate re-exported, with [`typed::TensorMap`] on every storage as its vector type
//!   and the caller's [`typed::ExecContext`] as its execution context.
//!
//! Every operation returns [`typed::Error`], for checked Generic rules as
//! well. A checked provider's failure is one of the `CheckedGeneric*`
//! variants; its typed cause, carrying the provider's own error, is the
//! [`std::error::Error::source`], recovered with `downcast_ref`.
//!
//! ```
//! use std::error::Error as _;
//! use symtn::typed::{CheckedGenericPlanError, Error};
//!
//! fn plan_cause<E: std::error::Error + 'static>(
//!     error: &Error,
//! ) -> Option<&CheckedGenericPlanError<E>> {
//!     match error {
//!         Error::CheckedGenericPlan(_) => error.source()?.downcast_ref(),
//!         _ => None,
//!     }
//! }
//! ```
//!
//! # Examples
//!
//! symtn supplies composable operations on symmetric tensors. A
//! [`typed::GradedSpace`] describes a leg; [`typed::TensorMap`] stores a map
//! `codomain <- domain` as reduced blocks. A shared [`typed::Runtime`] holds
//! prepared structural state and plan caches; the caller's engine executes.
//! Host is the default; CUDA transfers are explicit.
//!
//! Each example covers one topic, prints its results and asserts its key
//! invariants. Run a Host example with `cargo run -p symtn --example NAME`;
//! the network example belongs to `symtn-network`.
//!
//! - [spaces](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/spaces.rs): U(1), Z_3, fermion-parity, SU(2), CU(1) and product spaces; `dual`, `fuse`, `oplus`, `dim`, `degeneracy`.
//! - [tensors](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/tensors.rs): construction, blocks and fusion trees, scalar conversion, physical dense expansion and projection.
//! - [rearrange](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/rearrange.rs): `permute`, `transpose`, `repartition`, `adjoint`, `flip`, and fermionic `braid` and `twist` signs.
//! - [contract](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/contract.rs): `contract` with `ContractSpec`, `compose`, `otimes`, `contract_into` with `Dest`, traces, inner products and norms.
//! - [factorize](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/factorize.rs): QR, LQ, SVD, polar, null space, Hermitian and general eigendecompositions.
//! - [truncate](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/truncate.rs): `svd_trunc` under rank and error policies, `find_truncated` + `restrict_leg`, `embed_leg`.
//! - [matrix_functions](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/matrix_functions.rs): `exp`, a square root by `map_diagonal`, `inv`, `pinv`, `solve`.
//! - [threads](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/threads.rs): a `CpuEngine` over a `Pool` with a `PinStrategy` and a `CpuBatchPolicy`, and one engine per thread.
//! - [errors](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/errors.rs): matching typed errors, including `Unsupported` with `Alternative::Materialize`.
//! - [autodiff](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/autodiff.rs) (feature `autodiff`): `grad`, `jvp`, a Hessian-vector product, and a gradient through `svd_trunc` and `diagonal_pow`.
//! - [krylov](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/krylov.rs) (feature `krylov`): `eigsolve` and `linsolve` with a closure map.
//! - [cuda](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/cuda.rs) (feature `cuda`, needs a device): `place`, device `compose` and `svd_trunc`, compared with Host.
//! - [symtn-network contract](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn-network/examples/contract.rs): an MPS environment update with `contract!`, `network!` and `Network::plan`.

pub mod cache;
#[cfg(test)]
#[path = "../../tests/support/su2.rs"]
mod su2;
#[cfg(test)]
use symtn_core as sector_types;
#[cfg(test)]
#[path = "../../tests/support/tables.rs"]
mod tables;
// The shared leg builders name the facade as `symtn::`, as the integration
// tests that also include them do.
#[cfg(test)]
extern crate self as symtn;
#[cfg(test)]
#[path = "../../tests/support/fixtures.rs"]
mod fixtures;
// `fixtures` names the tolerance rule as `crate::numerics`, as the
// integration tests that also include it do.
#[cfg(test)]
use test_numerics::numerics;
#[cfg(test)]
#[path = "../../tests/support/legs.rs"]
mod legs;
#[cfg(all(test, feature = "autodiff", feature = "cgc-gen"))]
#[path = "../../tests/support/su3.rs"]
mod su3;
// Compiles the repository README quickstart as a doctest (never part of the
// shipped API; the README sits outside the package directory).
#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
struct ReadmeDoctests;
#[cfg(test)]
mod cache_concurrency_tests;
mod error;
pub mod expert;
#[cfg(feature = "krylov")]
pub mod krylov;
mod runtime;
pub mod scratch;
pub mod sector;
mod tensor_product;
#[cfg(test)]
mod test_cache;
pub mod typed;

/// Formula-first explanation of symtn's tensor-map convention, duals,
/// contractions, block layout, and weighted norms.
pub mod mathematics {
    #![doc = include_str!("mathematics.md")]
}

/// The workspace tolerance rule for arithmetic test comparisons
/// (`docs/testing_numerics.md`).
#[cfg(test)]
#[path = "../../tests/support"]
mod test_numerics {
    use num_complex::{Complex32, Complex64};
    pub(crate) mod numerics;
}

/// Variant predicates for unit tests: a test asserts which error it got, not
/// only that there was one. `InvalidArgument` and `Internal` are stringly, so
/// only their reason is matched.
#[cfg(test)]
mod test_errors;
