#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Symmetric tensors: graded spaces, tensor maps between them, and the
//! operations tensor-network algorithms are composed from, with TensorKit's
//! conventions.
//!
//! A program needs three things: a symmetry with its labels from [`sector`],
//! the types at this root, and an engine to compute with.
//!
//! ```
//! use symtn::sector::{charge, U1};
//! use symtn::{CpuEngine, Error, GradedSpace, Tensor};
//!
//! # fn main() -> Result<(), Error> {
//! let engine = &mut CpuEngine::serial();
//! // A U(1) leg: charge 0 twice, charge 1 once.
//! let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
//! // A map `v <- v`, stored as one dense block per charge.
//! let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1)?;
//! let b = a.compose(engine, &a)?;
//! assert_eq!(b.subblock_count(), 2);
//! # Ok(())
//! # }
//! ```
//!
//! # Modules
//!
//! Every public item has exactly one path.
//!
//! | Path | Holds |
//! |---|---|
//! | `symtn::` | spaces, tensors, their options and results, engines, [`Error`] |
//! | [`sector`] | the fusion rules, their labels, and the rule traits |
//! | [`bounds`] | the traits generic code writes as bounds, first of all [`TensorRule`](bounds::TensorRule) for the rule and [`TensorStore`](bounds::TensorStore) for the storage |
//! | [`error`] | the causes an [`Error`] carries |
//! | [`expert`] | storage, raw block views and keys, transfer observability |
//! | [`cache`], [`scratch`] | what the process and an engine keep between calls |
//! | `krylov` | feature `krylov`: the [krylov](https://docs.rs/krylov) crate, with [`Tensor`] as its vector type |
//! | [`mathematics`] | the formulas behind the conventions |
//!
//! # Items at the root
//!
//! | For | Items |
//! |---|---|
//! | Spaces and tensors | [`GradedSpace`], [`Tensor`], [`PhysicalDense`] |
//! | Engines | [`CpuEngine`] over a [`Pool`] placed by a [`ProcBind`], its [`CpuBatchPolicy`] and [`CpuBatchStrategy`]; [`Engine`], [`ExecContext`] and [`Engines`] in a function that takes any engine; [`Placement`], where a tensor's payload lies, and [`Device`], where one of its blocks lies |
//! | Scalars | [`Complex32`], [`Complex64`] beside `f32` and `f64` |
//! | Call arguments | [`ContractSpec`], [`Dest`], [`Side`], [`Duality`], [`Direction`], [`Truncation`], [`TruncationSpace`], [`LegSelection`], [`HermitianTol`], [`DecodeLimits`] |
//! | Factorization results | [`Svd`], [`Qr`], [`Lq`], [`LeftPolar`], [`RightPolar`], [`Eigh`], [`Eig`], [`SectorSpectrum`], [`TruncatedSelection`] |
//! | Reading blocks and files | [`CoupledBlock`], [`CoupledBlockPayload`], [`BlockFusionTrees`], [`FusionTreeLabels`], [`MultiplicityIndex`], [`PersistedScalar`] |
//! | Failures | [`Error`] |
//! | Many tensors of one structure | [`StackedTensor`], [`StructureSignature`], [`StackTruncation`] |
//! | Feature `cuda` | `CudaEngine`, `CudaDeviceId`, `CudaStorage`; `HeteroEngine` with `By`, `BlockShape`, `Mixed` and `Residency` for a payload split between Host and devices |
//! | Feature `autodiff` | `AdRuntime`, `AdSession`, `AdScalar`, `Tracked`, `DegeneracyPolicy`, `FactorizationAdTol`, `Caution`: gradients in TensorKit's dimension-weighted inner product, which differentiate again for higher derivatives |
//!
//! # Lie groups and the `cgc-gen` feature
//!
//! [`sector::Lie`] builds SU(N), Sp(2N), SO(N), the exceptional groups and
//! their products through the feature `cgc-gen`, which is on by default. With
//! `default-features = false, features = ["cpu-faer"]` it is off: only groups
//! whose simple factors are A1, B1, C1 or D2 (SU(2), SO(3), Spin(4), U(2), ...)
//! remain, and any other group returns
//! [`LieRuleError::MissingFeature`](sector::LieRuleError::MissingFeature).
//!
//! # Execution model
//!
//! A [`Tensor`] stores TensorKit-equivalent reduced blocks indexed by
//! fusion trees: one coupled sector per block, column-major inside. Every
//! operation is dispatched through the fusion rule its [`GradedSpace`]s own.
//! The rule, the scalar and the storage are type parameters; tensor rank and
//! sector content are runtime values. A category defined outside this
//! workspace enters through [`sector::CategoryRule`] and uses the same tensor
//! API as the built-in rules, where it satisfies the operation's bounds.
//!
//! **Execution.** Every numerical operation takes the caller's engine as its
//! first argument: a [`CpuEngine`] (serial, or over a [`Pool`] of threads) for
//! Host tensors. A function that forwards one takes `&mut impl ExecContext`,
//! which every [`Engine`] is. The caller owns the engine; symtn stores none.
//! Eager Host contractions and tree transforms keep their execution scratch in
//! the caller's CPU engine between calls ([`scratch`]). The dense provider is
//! Tenferro's colmat-backed CPU stack (`cpu-faer`). Prepared structural data is
//! process-wide ([`cache`]). `symtn-network` keeps its contraction plans in one
//! process-wide store and the idle step results of a network call in the engine
//! that ran it.
//!
//! One call holds the engine, so a call cannot be an argument of another one
//! (`a.scale(engine, 1.0 / a.norm(engine)?)` is the borrow error E0499): bind
//! the inner result first.
//!
//! ```
//! # use symtn::sector::{charge, U1};
//! # let engine = &mut symtn::CpuEngine::serial();
//! # let v = symtn::GradedSpace::new(U1, [(charge(0), 2)])?;
//! # let a: symtn::Tensor<_, f64> = symtn::Tensor::rand_with_seed(engine, [&v], [&v], 1)?;
//! let norm = a.norm(engine)?;
//! let unit = a.scale(engine, 1.0 / norm)?;
//! # assert!((unit.norm(engine)? - 1.0).abs() < 1e-12);
//! # Ok::<(), symtn::Error>(())
//! ```
//!
//! **Which contraction.** [`Tensor::contract`] takes any legs and needs a
//! symmetric braiding (bosonic or fermionic). For anyons, and for any category
//! without a braiding, use [`Tensor::planar_contract`], which takes the same
//! [`ContractSpec`] as long as no legs cross, or [`Tensor::compose`].
//!
//! **Parallelism.** One engine runs one operation at a time; to run
//! operations concurrently, hold one engine per thread and share the
//! tensors; the structure caches and the plan store are shared by every
//! thread of the process. Pool checkout and return and plan-cache and
//! structural-store access still synchronize briefly. A device operation
//! borrows the caller's CUDA engine, which owns its stream and allocation
//! domain; symtn takes no device lock and sets no process-wide device
//! configuration, and an operand of another engine is refused before any
//! work. No general lock-free, overlap, or outer-thread scaling guarantee is
//! made. See
//! `docs/backend_policy.md` for the ownership and synchronization model.
//!
//! # Examples
//!
//! Each example covers one topic, prints its results and asserts its key
//! invariants. Run a Host example with `cargo run -p symtn --example NAME`;
//! the network example belongs to `symtn-network`.
//!
//! - [spaces](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/spaces.rs): U(1), Z_3, fermion-parity, SU(2), CU(1) and product spaces, and Fibonacci anyons; `dual`, `fuse`, `oplus`, `dim`, `degeneracy`.
//! - [tensors](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/tensors.rs): construction, blocks and fusion trees, scalar conversion, plain arrays in the physical basis (no symmetry, and the SU(2) Heisenberg operator).
//! - [rearrange](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/rearrange.rs): `permute`, `transpose`, `repartition`, `adjoint`, `flip`, and fermionic `braid` and `twist` signs.
//! - [contract](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/contract.rs): `contract` with `ContractSpec`, `compose`, `otimes`, `contract_into` with `Dest`, traces, inner products and norms; `planar_contract` for anyons.
//! - [factorize](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/factorize.rs): QR, LQ, SVD, polar, null space, Hermitian and general eigendecompositions.
//! - [truncate](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/truncate.rs): `svd_trunc` under rank and error policies, `find_truncated` + `restrict_leg`, `embed_leg`; a complex tensor and its real `s`.
//! - [matrix_functions](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/matrix_functions.rs): `exp`, a square root by `map_diagonal`, `inv`, `pinv`, `solve`.
//! - [threads](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/threads.rs): a `CpuEngine` over a `Pool` with a `ProcBind` and a `CpuBatchPolicy`, and one engine per thread.
//! - [errors](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/errors.rs): matching typed errors, a cause recovered by its type, and `Unsupported` with `Alternative::Materialize`.
//! - [autodiff](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/autodiff.rs) (feature `autodiff`): `grad`, `jvp`, a Hessian-vector product, and a gradient through `svd_trunc` and `diagonal_pow`.
//! - [krylov](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/krylov.rs) (feature `krylov`): `eigsolve` and `linsolve` with a closure map.
//! - [cuda](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn/examples/cuda.rs) (feature `cuda`, needs a device): `place`, device `compose` and `svd_trunc`, compared with Host.
//! - [symtn-network contract](https://github.com/Ryo-wtnb11/symtn-rs/blob/main/symtn-network/examples/contract.rs): an MPS environment update with `contract!`, `network!` and `Network::plan`.

pub use facade_error::Error;
pub use num_complex::{Complex32, Complex64};
pub use symtn_core::{Device, MultiplicityIndex, Placement};
/// How a pooled [`CpuEngine`] spreads grouped dense blocks (the recoupling and
/// contraction GEMM batches and the sector-block factorizations) over its
/// threads.
///
/// The policy is an engine-owned setting symtn never overrides. The
/// default (`CpuBatchStrategy::Auto`) starts from
/// an equal-share placement, blocks largest first on the least loaded lane,
/// with at most as many lanes as the engine's batch decision; another
/// candidate placement replaces it only when it strictly improves the
/// modeled score, and each block runs on its lane's whole thread share
/// (the cost model and the candidates: `docs/backend_policy.md`, "Parallel
/// execution"). A forced policy (`Inner`, `Outer`, `Split`, `Sequential`) is
/// instead placed by the engine's batch decision, which is
/// then authoritative. A caller can still give each GEMM the whole pool:
/// `CpuEngine::new(pool).with_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Inner))`,
/// or `set_batch_policy` on an existing engine.
///
pub use symtn_dense::CpuBatchPolicy;
#[cfg(feature = "cuda")]
pub use symtn_dense::CudaDeviceId;
/// The caller-owned engine every device operation borrows, opened by
/// `CudaEngine::open(CudaDeviceId::from_ordinal(0))`.
///
/// Opening an engine compiles tenferro-gpu's device kernels with NVRTC, seconds
/// per kernel module, so hold one long-lived engine per device (and thread)
/// rather than one per task. `TENFERRO_CUDA_ARTIFACT_CACHE=<dir>` persists the
/// compiled kernels in `<dir>` for later engines and processes.
///
#[cfg(feature = "cuda")]
pub use symtn_dense::CudaEngine;
pub use symtn_dense::{CpuBatchStrategy, CpuEngine, Engine, Pool, ProcBind};
pub use symtn_matrixalgebra::{
    Eig, Eigh, HermitianTol, LeftPolar, Lq, Qr, RightPolar, Svd, Truncation, TruncationSpace,
};
/// The payload storage of a tensor on a CUDA device.
///
#[cfg(feature = "cuda")]
pub use symtn_tensors::cuda::CudaStorage;
/// The seam `symtn-network` drives; not part of the facade.
#[doc(hidden)]
pub use typed::__network;
/// The operation markers in the bounds of the stacked factorizations, and the
/// types their own signatures name; not part of the facade.
#[doc(hidden)]
pub mod __stack_op {
    pub use symtn_matrixalgebra::seam::op::{
        EighFull, LeftNull, LeftPolar, LqCompact, LqFull, QrCompact, QrFull, RightNull, RightPolar,
        SvdCompact, SvdFull,
    };
    pub use symtn_matrixalgebra::seam::{EighFullDyn, SvdFullFactorsDyn};
    pub use symtn_matrixalgebra::BoundDynFactor;
}
#[cfg(feature = "autodiff")]
pub use typed::{
    AdRuntime, AdScalar, AdSession, Caution, DegeneracyPolicy, FactorizationAdTol, Tracked,
};
pub use typed::{
    BlockFusionTrees, ContractSpec, CoupledBlock, CoupledBlockPayload, DecodeLimits, Dest,
    Direction, Duality, Engines, ExecContext, FusionTreeLabels, GradedSpace, LegSelection,
    PersistedScalar, PhysicalDense, SectorSpectrum, Side, StackTruncation, StackedTensor,
    StructureSignature, Tensor, TruncatedSelection,
};
#[cfg(feature = "cuda")]
pub use typed::{BlockShape, By, HeteroEngine, Mixed, Residency};

pub mod bounds;
pub mod cache;
#[cfg(test)]
#[path = "../../tests/support/su2.rs"]
mod su2;
#[cfg(test)]
use symtn_core as sector_types;
#[cfg(all(test, feature = "autodiff"))]
#[path = "../../tests/support/alternating_category.rs"]
mod alternating_category;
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
// What the facade refuses at compile time: device types without the feature,
// and an internal kernel reached through a nameable bound.
#[cfg_attr(
    not(feature = "cuda"),
    doc = "```compile_fail\nuse symtn::CudaStorage;\n```"
)]
#[cfg_attr(
    not(feature = "cuda"),
    doc = "```compile_fail\nuse symtn::Tensor;\nfn no_cuda<R>(tensor: &Tensor<R, f64>, engine: &mut symtn::CudaEngine) { let _ = tensor.place(engine); }\n```"
)]
#[doc = "```compile_fail,E0061\nfn leak<D: symtn::bounds::FactorScalar>(_: Vec<D>) { let _ = D::dense_into_vec(todo!()); }\n```"]
#[cfg(doctest)]
struct CapabilityGuards;
#[cfg(test)]
mod cache_concurrency_tests;
mod engine_lease;
pub mod error;
pub mod expert;
mod facade_error;
#[cfg(feature = "krylov")]
pub mod krylov;
pub mod scratch;
pub mod sector;
mod tensor_product;
#[cfg(test)]
mod test_cache;
mod typed;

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
