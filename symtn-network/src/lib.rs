#![forbid(unsafe_code)]

//! # symtn-network — contraction planning and execution for the symtn user layer
//!
//! The planner half (labels, [`NetworkIR`], cost models, optimizer trait,
//! [`ContractionPlan`], slicing) is **pure structure** over labels and leg
//! dimensions and never touches tensor data. Execution takes operands of one
//! storage, typed Host [`symtn::Tensor`]s or, with the `cuda`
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
//!   -> PlannedNetwork::execute(&[&Tensor<R, D>], &mut workspace) -> Tensor<R, D>
//! ```
//!
//! [`Network::contract`] runs the same pipeline eagerly through the
//! process's topology-keyed plan cache ([`plan_cache`]); each engine keeps
//! the step results of its calls for the next one.
//! [`Network::contract_into`] does so into an existing tensor.
//!
//! There is **no einsum-string parser**: labels are per-operand
//! identifier lists given to [`Network::new`] and lower directly to
//! [`NetworkIR`]. [`network!`] writes the same network in index notation,
//! checks its label structure at compile time, and returns it with its
//! operands; [`contract!`] also contracts it. [`planar!`] contracts tensors
//! in the same notation without crossing legs, which anyonic rules need.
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

#[doc(hidden)]
pub mod __macros;
#[doc(hidden)]
pub mod __planar;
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
/// | `c[i; k] = …` | writes into the existing tensor `c`; returns `()` |
/// | `c[i; k] += …`, `c[i; k] -= …` | adds to `c`, or subtracts from it |
/// | no left-hand side | every label contracted; returns the scalar `D` through [`symtn::Tensor::scalar`] on the same engine, so it needs a Host tensor over multiplicity-free sectors (as does `[] :=` followed by `.scalar(engine)`); checked-generic operands (e.g. SU(N)) and CUDA operands write `[] :=` and keep the rank-0 tensor |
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
/// use `Tensor::trace_pairs` first), a label on three legs (a
/// hyperedge), a sum (`+`, `-`), a scalar factor, an unpaired or unknown
/// label, an indexed
/// operand such as `w[0][i; j]` (write `(w[0])[i; j]`), and a named output
/// `c[i; k] := …` (write `let c = contract!(&mut engine, [i; k] := …)?`).
///
/// The result is `Result<T, T::Error>` of [`Network::contract`] (or
/// `Result<D, T::Error>` without a left-hand side): an operand whose tensor
/// does not match its written labels or `;` split is a run-time error,
/// decided before the plan lookup.
///
/// On a Fermionic rule a contraction carries the supertrace sign, as in
/// `@tensor`; [`planar!`] is the composition, without it.
///
/// # Writing into an existing tensor
///
/// `=`, `+=` and `-=` call [`Network::contract_into`]: the last contraction
/// writes into `c`, without a tensor for the result. Use them where a loop
/// writes or adds up results of one shape. `c` is a name, a field chain, or
/// `(expr)` for another place such as `(sites[0])`, and may be a mutable
/// reference. A call that is refused, for example because `c` has another
/// space, leaves `c` unchanged. `c` cannot also be an operand: that is a
/// borrow error. Tracked tensors are immutable, so they are refused.
///
/// `c` must own its data. A clone shares the data of the original, and so may
/// the result of a single operand, `[i; j] := a[i; j]`; writing into such a
/// tensor is refused. `a.scale(engine, one)?`, multiplying by one, copies the
/// data instead (after `materialize` if it is a `conj`).
///
/// A generic function that writes into a tensor is written over `R, D, S` with
/// the bound `Tensor<R, D, S>: NetworkOperand<Error = Error>`, as in the table
/// of [`TensorStore`](symtn::bounds::TensorStore); one over
/// `T: NetworkOperand` can only use `:=`.
///
/// The expansion names `::symtn_network`, so the calling crate must depend
/// on `symtn-network` under that name.
///
/// ```
/// use symtn::sector::{charge, U1};
/// use symtn::{CpuEngine, Error, GradedSpace, Tensor};
/// use symtn_network::contract;
///
/// # fn main() -> Result<(), Error> {
/// let mut engine = CpuEngine::serial();
/// let v = GradedSpace::new(
///     U1,
///     [(charge(-1), 1), (charge(0), 2), (charge(1), 1)],
/// )?;
/// let a = Tensor::<U1, f64>::rand_with_seed(&mut engine, [&v], [&v], 1)?;
/// let b = Tensor::<U1, f64>::rand_with_seed(&mut engine, [&v], [&v], 2)?;
/// let c = contract!(&mut engine, [i; k] := a[i; j] * b[j; k])?;
/// assert_eq!((c.codomain_rank(), c.domain_rank()), (1, 1));
/// let trace: f64 = contract!(&mut engine, a[i; j] * b[j; i])?;
/// let rank0 = contract!(&mut engine, [] := a[i; j] * b[j; i])?;
/// assert!((trace - rank0.scalar(&mut engine)?).abs() <= 1e-12 * trace.abs().max(1.0));
///
/// let mut sum = a.zeros_like(&mut engine)?;
/// contract!(&mut engine, sum[i; k] += a[i; j] * b[j; k])?; // sum = a b
/// contract!(&mut engine, sum[i; k] -= b[i; j] * a[j; k])?; // sum = a b - b a
/// # let ba = contract!(&mut engine, [i; k] := b[i; j] * a[j; k])?;
/// # let expected = c.sub(&mut engine, &ba)?;
/// # assert!(sum.sub(&mut engine, &expected)?.norm(&mut engine)? <= 1e-12 * c.norm(&mut engine)?);
/// # Ok(())
/// # }
/// ```
///
/// A destination that is also an operand does not compile:
///
/// ```compile_fail,E0502
/// # use symtn::{Tensor, sector::U1};
/// # fn f(engine: &mut symtn::CpuEngine, c: &mut Tensor<U1, f64>, b: &Tensor<U1, f64>) {
/// let _ = symtn_network::contract!(engine, c[i; k] += c[i; j] * b[j; k]);
/// # }
/// ```
pub use symtn_macros::contract;

/// Contracts tensors written in index notation without crossing legs,
/// like TensorKit's `@planar`:
/// `planar!(&mut engine, [i; k] := a[i; j] * b[j; k])?`.
///
/// It takes tensors over every rule, anyonic ones included, for which
/// [`contract!`] has no meaning: it runs
/// [`Tensor::planar_contract`](symtn::Tensor::planar_contract) for each pair,
/// and the axis numbers of each [`ContractSpec`](symtn::ContractSpec) come from
/// the labels. A single tensor is rotated with
/// [`Tensor::transpose`](symtn::Tensor::transpose).
/// An expression that would cross legs is a compile error.
///
/// | Written | Meaning |
/// |---|---|
/// | `[i; k] := …` | a new tensor, codomain `i`, domain `k` |
/// | `[i, k] := …`, `[i k] := …` | a new tensor with every leg in the codomain |
/// | `[] := …` | a rank-0 tensor |
/// | `c[i; k] = …` | writes into the existing tensor `c`; returns `()` |
/// | `c[i; k] += …`, `c[i; k] -= …` | adds to `c`, or subtracts from it |
/// | no left-hand side | every label contracted; returns the scalar `D` of Host tensors |
/// | `a[i, j; k]` | operand `a`, labels in its leg order; the `;` must sit at its codomain rank, checked at run time |
/// | `conj(a)[i; j]` | the adjoint of `a`, labels in `a`'s own leg order |
/// | `svd.u[i; s]`, `(expr)[i; s]` | a field chain, or any other expression in parentheses (`?` inside is the caller's) |
/// | `a[..] * b[..] * c[..]` | contracted in this order, from left to right |
/// | `a[..] * (b[..] * c[..])` | the product in parentheses first |
/// | a label on two operands | contracted; on one operand and the left-hand side: open |
///
/// The written order is the order of execution, and there is no search for a
/// better one: for a planar network it also decides whether every step is
/// planar. At most one intermediate result per open parenthesis is alive
/// beside the running product.
///
/// # Writing into an existing tensor
///
/// `c` is written like an operand: a name, a field chain, or `(expr)` for
/// another place such as `(sites[0])`, and may be a mutable reference. Its
/// space must be that of the product with these labels. The last contraction
/// writes into it directly, without a tensor for the product
/// ([`Tensor::planar_contract_into`](symtn::Tensor::planar_contract_into), or
/// [`Tensor::transpose_into`](symtn::Tensor::transpose_into) for one factor),
/// and a call that these operations or the label check refuse leaves it
/// unchanged. `c` cannot also be a factor: that is a borrow error.
///
/// `c` must own its data. A clone shares the data of the original, and so may
/// the result of a single factor, `[a; b] := y[a; b]` (with `conj` it is a
/// view of `y`); writing into such a tensor is refused. To get a tensor of
/// your own, call `y.materialize(engine)?.scale(engine, one)?`: multiplying by
/// one copies the data.
///
/// # When legs do not cross
///
/// The boundary of a tensor is the circle of its codomain labels followed by
/// its domain labels in reverse: `a[i, j; k, l]` has the boundary
/// `i, j, l, k`. Two rules decide, and the compile error names the labels:
///
/// - In each contraction of two factors, the contracted labels are next to
///   each other on both boundaries, and the second factor meets them in
///   reverse order. The result has the boundary of what stays open: the rest
///   of the first factor, then the rest of the second. Two factors without a
///   common label may turn freely: their boundaries join at any two points.
/// - The left-hand side has the boundary of the final result, read from any
///   starting point. The `;` may sit anywhere.
///
/// # Differences from `contract!`
///
/// - On a bosonic rule the two return the same tensor. On a Fermionic rule
///   `planar!` is the composition, without the supertrace sign.
/// - Contractions of Host tensors only: a device tensor is refused with
///   `Error::UnsupportedOnDevice`, and a tracked one with
///   `Error::UnsupportedAutodiff`. Without a left-hand side both are a type
///   error at compile time.
/// - No plan and no cache.
///
/// Not available yet, each a compile error with a hint: scalar factors, sums,
/// a trace within one operand, and the crossing `tau`.
///
/// An operand whose tensor does not match its written labels or `;` is a
/// run-time [`Error::InvalidArgument`](symtn::Error::InvalidArgument), decided
/// before anything is computed. Operands are evaluated once, in written order,
/// then the destination, then the engine, so an operand expression may use the
/// engine and read the destination.
/// The calling crate must depend on `symtn-network` under that name.
///
/// ```
/// use symtn::sector::{object, Anyon};
/// use symtn::{Complex64, CpuEngine, Error, GradedSpace, Tensor};
/// use symtn_network::planar;
///
/// # fn main() -> Result<(), Error> {
/// // A leg that carries the Fibonacci anyon τ with degeneracy 2.
/// let v = GradedSpace::new(Anyon::fibonacci(), [(object(1), 2)])?;
///
/// let mut engine = CpuEngine::serial();
/// let gate = Tensor::<_, Complex64>::rand_with_seed(&mut engine, [&v, &v], [&v, &v], 1)?;
/// // A two-site tensor: bond and site on each side. The site `d` is a dual leg
/// // because it stands in the domain and meets the domain of the gate.
/// let theta =
///     Tensor::<_, Complex64>::rand_with_seed(&mut engine, [&v, &v], [&v, &v.dual()?], 2)?;
/// let next = planar!(&mut engine, [l, a; r, b] := gate[a, b; c, d] * theta[l, c; r, d])?;
/// assert_eq!((next.codomain_rank(), next.domain_rank()), (2, 2));
/// // Its expectation value, a scalar.
/// let value = planar!(
///     &mut engine,
///     gate[a, b; c, d] * theta[l, c; r, d] * conj(theta)[l, a; r, b]
/// )?;
/// let same = planar!(&mut engine, next[l, a; r, b] * conj(theta)[l, a; r, b])?;
/// assert!((value - same).norm() <= 1e-12 * value.norm().max(1.0));
///
/// // `theta - gate * theta`, without a new tensor for the product. Scaling
/// // by one copies `theta`; a clone would share its data and be refused.
/// let mut change = theta.scale(&mut engine, Complex64::new(1.0, 0.0))?;
/// planar!(&mut engine, change[l, a; r, b] -= gate[a, b; c, d] * theta[l, c; r, d])?;
/// let expected = theta.sub(&mut engine, &next)?;
/// let residual = change.sub(&mut engine, &expected)?.norm(&mut engine)?;
/// assert!(residual <= 1e-12 * expected.norm(&mut engine)?);
/// # Ok(())
/// # }
/// ```
///
/// Labels in an order that crosses legs do not compile:
///
/// ```compile_fail
/// # use symtn::{Error, Tensor, sector::U1};
/// # fn f(engine: &mut symtn::CpuEngine, gate: &Tensor<U1, f64>, theta: &Tensor<U1, f64>) {
/// let _ = symtn_network::planar!(engine, [l, a; r, b] := gate[a, b; c, d] * theta[l, d; r, c]);
/// # }
/// ```
///
/// Neither does a destination that is also a factor:
///
/// ```compile_fail,E0502
/// # use symtn::{Tensor, sector::U1};
/// # fn f(engine: &mut symtn::CpuEngine, c: &mut Tensor<U1, f64>, b: &Tensor<U1, f64>) {
/// let _ = symtn_network::planar!(engine, c[i; k] += c[i; j] * b[j; k]);
/// # }
/// ```
pub use symtn_macros::planar;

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
/// [`symtn::Tensor::scalar`].
///
/// The operands are borrowed past the macro call, so each must be a place
/// that outlives the borrow (a binding or a field chain); a parenthesized
/// operand that creates a temporary is for [`contract!`].
///
/// ```
/// use symtn::sector::{charge, U1};
/// use symtn::{CpuEngine, Error, GradedSpace, Tensor};
/// use symtn_network::{contract, network, GreedyDenseOptimizer, NetworkExecutionWorkspace};
///
/// # fn main() -> Result<(), Error> {
/// let mut engine = CpuEngine::serial();
/// let v = GradedSpace::new(U1, [(charge(-1), 1), (charge(0), 2), (charge(1), 1)])?;
/// let a = Tensor::<U1, f64>::rand_with_seed(&mut engine, [&v], [&v], 1)?;
/// let b = Tensor::<U1, f64>::rand_with_seed(&mut engine, [&v], [&v], 2)?;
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
