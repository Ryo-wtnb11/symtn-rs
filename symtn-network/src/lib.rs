#![forbid(unsafe_code)]

//! # symtn-network — contraction planning and execution for the symtn user layer
//!
//! The planner half (labels, [`NetworkIR`], cost models, optimizer trait,
//! [`ContractionPlan`], slicing) is **pure structure** over labels and leg
//! dimensions and never touches tensor data. Execution takes operands of one
//! storage, typed Host [`symtn::TensorMap`]s or, with the `cuda`
//! feature, CUDA or `Mixed` ones, and runs the same schedule for each;
//! explicit execution also takes a caller-owned typed workspace. With the
//! `autodiff` feature, [`Network::contract`] and [`contract!`] also take
//! tracked tensors in their `AdSession`: the steps are the tracked pairwise
//! contractions, so the network differentiates by their rules (unsliced
//! [`PlannedNetwork::execute`] too; a sliced plan refuses them).
//!
//! ## Pipeline
//!
//! ```text
//! Network::new(labels) ->  Network (label lists + conj markers + output)
//!   -> NetworkIR + DenseCostModel        (per-label dimension map)
//!   -> DenseContractionOptimizer         (greedy by default)
//!   -> ContractionPlan                   (reusable, serializable)
//!   -> PlannedNetwork::execute(&[&TensorMap<R, D>], &mut workspace) -> TensorMap<R, D>
//! ```
//!
//! [`Network::contract`] runs the same pipeline eagerly through the
//! process's topology-keyed plan cache ([`plan_cache`]); each engine keeps
//! the step results of its calls for the next one.
//!
//! There is **no einsum-string parser**: labels are per-operand
//! identifier lists given to [`Network::new`] and lower directly to
//! [`NetworkIR`]. [`network!`] writes the same network in index notation,
//! checks its label structure at compile time, and returns it with its
//! operands; [`contract!`] also contracts it.
//!
//! ## Path search and slicing
//!
//! - **Order search**: [`GreedyDenseOptimizer`] (the deterministic default)
//!   and [`LabelOrderDenseOptimizer`]; the optional `omeco` feature adds
//!   `OmecoOptimizer` (exact search and TreeSA). An order found elsewhere,
//!   e.g. by cotengra in the application, enters through
//!   [`ContractionPlan::from_active_pair_path`].
//! - **Sliced execution**: [`Sliced`] wraps any order search and chooses the
//!   sliced labels on the order it returns (given labels, or greedily under a
//!   width target); [`Network::plan`] lowers them against the tensors, and
//!   [`PlannedNetwork::execute`] runs the slices under the workspace's payload
//!   ceiling
//!   ([`NetworkExecutionWorkspace::with_payload_ceiling`]).

#[cfg(test)]
#[path = "../../tests/support/isolation.rs"]
mod isolation;
#[cfg(all(test, feature = "cuda"))]
#[path = "../../tests/support/legs.rs"]
mod legs;
#[cfg(test)]
#[path = "../../tests/support/su2.rs"]
mod su2;
#[cfg(test)]
use symtn_core as sector_types;
#[cfg(test)]
extern crate self as symtn_network;

#[cfg(test)]
#[path = "../../symtn/tests/braiding_probe/mod.rs"]
mod braiding_probe;
#[cfg(all(test, feature = "cgc-gen"))]
#[path = "../tests/support/injected_generic.rs"]
mod injected_generic;

mod cost;
mod error;
mod ir;
mod labels;
mod network;
#[cfg(feature = "omeco")]
mod omeco_optimizer;
mod optimizer;
mod plan;
mod plancache;
#[cfg(test)]
mod probe;
mod slice;
mod stepflow;
mod tree;

pub use cost::{DenseCostModel, DenseTensorInfo};
pub use error::{ContractError, Result};
pub use ir::{HyperEdge, NetworkIR, TensorNode};
pub use labels::{TemporaryLabel, TensorAxis, TensorId};
pub use network::{
    Network, NetworkExecutionWorkspace, NetworkOperand, PlannedNetwork, SymmetricSliceStats,
};
/// omeco's TreeSA configuration, for [`crate::OmecoOptimizer::TreeSa`]: `TreeSA`
/// and the types of its fields, so callers need no direct omeco dependency.
#[cfg(feature = "omeco")]
pub mod omeco {
    pub use ::omeco::{expr_tree::DecompositionType, Initializer, ScoreFunction, TreeSA};
}
#[cfg(feature = "omeco")]
pub use omeco_optimizer::OmecoOptimizer;
pub use optimizer::{
    ContractionStep, DenseContractionOptimizer, GreedyDenseOptimizer, LabelOrderDenseOptimizer,
};
pub use plan::{ActivePair, ContractionPlan};
pub use plancache::{
    Optimizer, PlanCacheConfig, PlanCacheStats, ReplanPolicy, WorkspaceStats,
    DEFAULT_PLAN_CACHE_CAPACITY, DEFAULT_REPLAN_DRIFT_FACTOR,
};

/// Control of the contraction-plan cache behind [`Network::contract`]: one
/// process-wide store of plans with its configuration and counters, and
/// per-engine idle workspaces. The shape of `symtn::cache`.
///
/// # Bound
///
/// The engine's extension store is the only byte bound: the idle workspaces
/// share its limits with the engine's eager scratch, and a call whose
/// workspaces do not fit sheds those too large to fit even alone, then the
/// least recently parked ones. Unless the caller set the store's byte limit, a
/// CPU engine raises it to hold the Host workspace of the network that ran last
/// at any size, and for at most 64 MiB of the others beyond that
/// ([`symtn::scratch`](symtn::scratch#bound)). This bounds the raise, not what
/// is kept: idle workspaces of any network may fill the room a larger one
/// raised the limit for, until [`symtn::scratch::trim`]. There is no dedicated
/// network budget, a tradeoff: networks that alternate with more step results
/// than the limit holds reallocate them on every call. Tenferro's own procedure
/// sets a limit that holds them:
///
/// ```
/// use std::num::NonZeroUsize;
/// use symtn::CpuEngine;
/// use tenferro_runtime::ExecutionEngine;
///
/// let mut engine = CpuEngine::serial();
/// let bytes = 512 << 20;
/// let mut store = engine.take_extension_caches();
/// store.set_limits(store.limits().with_max_retained_bytes(NonZeroUsize::new(bytes).unwrap()));
/// engine.restore_extension_caches(store);
/// ```
///
/// [`PlanCacheConfig::capacity`] also bounds how many idle workspaces an
/// engine keeps. `enabled: false` drops the plans and makes later calls keep
/// nothing, but leaves the workspaces engines already keep;
/// [`symtn::scratch::trim`] releases an engine's workspaces at once.
pub mod plan_cache {
    pub use crate::plancache::{clear, config, configure, load, save, stats, workspace_stats};
}
pub use slice::{
    DegeneracyRange, SectorSlice, SliceKind, SliceLabels, SlicePlan, Sliced, SlicedPlan,
    SymmetricIndexSlice, SymmetricSlicePlan,
};
pub use tree::ContractionTree;

/// Contracts a network written in index notation, like TensorOperations'
/// `@tensor`: `contract!(&mut engine, [i; k] := a[i; j] * b[j; k])?`.
///
/// The first argument is the caller's execution context (any `&mut`
/// expression that [`Network::contract`] accepts, such as an engine), evaluated
/// once; the contraction and any scalar readback run on it. It is
/// [`network!`] plus [`Network::contract`], nothing more: each call site
/// builds its `Network` once (in a `static`), and every call contracts the
/// operands through the process's plan cache, on Host and CUDA operands
/// alike. To choose the optimizer, take the network from [`network!`] and
/// call [`Network::plan`].
///
/// | Written | Meaning |
/// |---|---|
/// | `[i; k] := …` | a new tensor, codomain `i`, domain `k` (the output's `;` position) |
/// | `[i, k] := …`, `[i k] := …` | a new tensor with every leg in the codomain |
/// | `[] := …` | a rank-0 tensor |
/// | no left-hand side | every label contracted; returns the scalar `D` through [`symtn::TensorMap::scalar`] on the same engine, so it needs a Host tensor over multiplicity-free sectors (as does `[] :=` followed by `.scalar(engine)`); checked-generic operands (e.g. SU(N)) and CUDA operands write `[] :=` and keep the rank-0 tensor |
/// | `a[i, j; k]` | operand `a`, labels in its leg order; the `;` must sit at its codomain rank, checked at run time |
/// | `a[i, j]` (no `;`) | every leg of `a` in the codomain: `a` must have domain rank 0 |
/// | `conj(a)[i; j]` | the adjoint of `a`, labels in `a`'s own leg order (the [`Network::new`] `conj` convention) |
/// | `svd.u[i; s]`, `t.0.0[i; s]` | an identifier or a field chain, as written |
/// | `(expr)[i; s]` | any other operand expression, in parentheses (`?` inside is the caller's) |
/// | `*` | joins the operands |
/// | a label twice | contracted; once plus once on the left-hand side: open |
///
/// Labels are identifiers, separated by `,` or spaces. Compile errors, each
/// with a hint: a label repeated within one operand (an intra-operand trace,
/// use `TensorMap::trace_pairs` first), a label on three legs (a
/// hyperedge), a sum (`+`, `-`), a scalar factor, `=` and `+=` (a `Network`
/// has no destination API), an unpaired or unknown label, an indexed
/// operand such as `w[0][i; j]` (write `(w[0])[i; j]`), and a named output
/// `c[i; k] := …` (write `let c = contract!(&mut engine, [i; k] := …)?`).
///
/// The result is `Result<T, T::Error>` of [`Network::contract`] (or
/// `Result<D, T::Error>` without a left-hand side): an operand whose tensor
/// does not match its written labels or `;` split is a run-time error,
/// decided before the plan lookup.
///
/// The expansion names `::symtn_network`, so the calling crate must depend
/// on `symtn-network` under that name.
///
/// ```
/// use symtn::sector::{charge, U1FusionRule};
/// use symtn::{CpuEngine, Error, GradedSpace, TensorMap};
/// use symtn_network::contract;
///
/// # fn main() -> Result<(), Error> {
/// let mut engine = CpuEngine::serial();
/// let v = GradedSpace::new(
///     U1FusionRule,
///     [(charge(-1), 1), (charge(0), 2), (charge(1), 1)],
/// )?;
/// let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(&mut engine, [&v], [&v], 1)?;
/// let b = TensorMap::<U1FusionRule, f64>::rand_with_seed(&mut engine, [&v], [&v], 2)?;
/// let c = contract!(&mut engine, [i; k] := a[i; j] * b[j; k])?;
/// assert_eq!((c.codomain_rank(), c.domain_rank()), (1, 1));
/// let trace: f64 = contract!(&mut engine, a[i; j] * b[j; i])?;
/// let rank0 = contract!(&mut engine, [] := a[i; j] * b[j; i])?;
/// assert!((trace - rank0.scalar(&mut engine)?).abs() <= 1e-12 * trace.abs().max(1.0));
/// # Ok(())
/// # }
/// ```
pub use symtn_macros::contract;

/// The [`Network`] of an index-notation expression, with its operands:
/// `let (network, operands) = network!([i; k] := a[i; j] * b[j; k]);`.
///
/// It takes exactly the notation of [`contract!`] (without the engine), with
/// the same compile-time checks, and builds the same `Network` once per call
/// site (in a `static`). It returns `(&'static Network, [&T; N])`, the
/// operands borrowed in written order, and runs nothing: pass both to
/// [`Network::contract`], or plan them with [`Network::plan`] (an optimizer
/// or [`Sliced`]) and run [`PlannedNetwork::execute`] repeatedly.
/// `contract!(engine, …)` is `network!(…)` followed by
/// `network.contract(engine, &operands)`. Without a left-hand side the
/// network's output is rank 0, as for `[] :=`; read the scalar with
/// [`symtn::TensorMap::scalar`].
///
/// The operands are borrowed past the macro call, so each must be a place
/// that outlives the borrow (a binding or a field chain); a parenthesized
/// operand that creates a temporary is for [`contract!`].
///
/// ```
/// use symtn::sector::{charge, U1FusionRule};
/// use symtn::{CpuEngine, Error, GradedSpace, TensorMap};
/// use symtn_network::{contract, network, GreedyDenseOptimizer, NetworkExecutionWorkspace};
///
/// # fn main() -> Result<(), Error> {
/// let mut engine = CpuEngine::serial();
/// let v = GradedSpace::new(U1FusionRule, [(charge(-1), 1), (charge(0), 2), (charge(1), 1)])?;
/// let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(&mut engine, [&v], [&v], 1)?;
/// let b = TensorMap::<U1FusionRule, f64>::rand_with_seed(&mut engine, [&v], [&v], 2)?;
/// let (network, operands) = network!([i; k] := a[i; j] * conj(b)[k; j]);
/// let planned = network.plan(&operands, &GreedyDenseOptimizer)?;
/// let mut workspace = NetworkExecutionWorkspace::default();
/// let c = planned.execute(&mut engine, &operands, &mut workspace)?;
/// let expected = contract!(&mut engine, [i; k] := a[i; j] * conj(b)[k; j])?;
/// assert_eq!(c.dense_data()?, expected.dense_data()?);
/// # Ok(())
/// # }
/// ```
pub use symtn_macros::network;

/// The workspace tolerance rule for arithmetic test comparisons
/// (`docs/testing_numerics.md`).
#[cfg(test)]
#[path = "../../tests/support"]
mod test_numerics {
    use symtn::{Complex32, Complex64};
    pub(crate) mod numerics;
}
