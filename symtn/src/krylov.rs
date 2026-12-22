//! Krylov methods on symmetric tensors (feature `krylov`).
//!
//! The [krylov](https://docs.rs/krylov) crate, re-exported so that an
//! application names exactly the krylov version whose [`Vector`] trait
//! [`TensorMap`] implements, on every storage: Host, a CUDA device
//! (`CudaStorage`, feature `cuda`) and a payload split between them
//! (`Mixed`, feature `cuda`). Every krylov solver then runs directly on
//! tensors. For `eigsolve`, `exponentiate`, `linsolve` and the Arnoldi
//! solvers a linear map is any closure
//! `FnMut(&mut (dyn ExecContext + 'static), &TensorMap<R, D, S>, &mut TensorMap<R, D, S>) -> Result<(), FacadeError<R>>`;
//! `svdsolve` also needs the adjoint, so its map is a type of your own
//! implementing [`AdjointMap`].
//!
//! # The context is the caller's execution context
//!
//! [`Vector::Context`] is [`dyn ExecContext`](crate::typed::ExecContext), the
//! execution context every other symtn operation takes: the caller's engine.
//! The caller passes `&mut engine` as the last argument of each solver and
//! workspace constructor, where a concrete engine coerces to the context
//! without a `dyn` binding; krylov forwards that one borrow to every vector
//! operation and to the linear map, which therefore receives the context as
//! its first argument instead of capturing it. symtn creates and stores no engine of its own: the solver runs on the
//! caller's threads, and an engine that cannot run the vectors' operations
//! (a CUDA engine for Host vectors, a broken pool, a `HeteroEngine` without
//! the engine of one of a `Mixed` vector's devices) is refused with the same
//! typed error as any other value operation on that storage, as
//! `krylov::Error::Vector`.
//!
//! # The vector operations
//!
//! Each is one public symtn operation, with TensorKit's `VectorInterface`
//! semantics (TensorKit 0.17.1 `src/tensors/vectorinterface.jl`):
//!
//! | `krylov::Vector` | symtn | TensorKit |
//! |---|---|---|
//! | `similar` | [`TensorMap::zeros_like`] | `zerovector` |
//! | `copy_from(x)` | `x.axpby_into(engine, Dest::overwrite(self))` | `scale!(ty, tx, 1)` |
//! | `axpby(a, x, b)` | `x.axpby_into(engine, Dest::scaled(self, a, b))` | `add!(ty, tx, α, β)` |
//! | `inner(y)` | [`TensorMap::inner`] | `inner` |
//! | `norm` | [`TensorMap::norm`]`(2.0)` | `norm` |
//!
//! On a device or a `Mixed` payload each operation runs where the blocks
//! lie. `similar` keeps `self`'s residency; `copy_from` and `axpby` keep the
//! destination's and stage only the blocks of `x` that lie on another
//! device; `inner` stages `y`'s blocks that lie elsewhere than `self`'s and
//! downloads per-tile partial sums, never payload; `norm` moves no payload.
//! The weighted sum runs in global block order whatever the residency, so
//! the scalars do not depend on where a block lies.
//!
//! `inner` and `norm` are weighted by the quantum dimension of each coupled
//! sector, so they are the Frobenius inner product and norm of the full
//! tensor; `axpby` with `b = 0` overwrites without reading `self`, as krylov
//! requires. Everything works in place on the reduced-block payload. On the
//! Host only `similar` allocates (one payload), except that on a team engine
//! a forked `inner` or `norm` allocates its chunk partials (and, for a
//! non-abelian rule, one weight per coupled sector), a count that does not
//! grow with the payload. Each operation splits its payload across the engine's team when
//! the payload pays for that section (see [`TensorMap::inner`]). `norm`
//! accumulates in `f64` and is narrowed once for `f32`/`Complex32`. On a
//! `Mixed` payload every operation also builds a staging plan of O(#blocks)
//! words and pays a fixed per-operation cost (a scoped thread per working
//! part when more than one part works), which dominates for small payloads:
//! a small vector belongs on one device.
//!
//! # Residency through a solve
//!
//! Every workspace vector is `similar` to the vector the workspace is built
//! from, and a solver's returned vectors are `similar` to its start vector,
//! so they all share that residency. Two rules keep a solve free of
//! transfers between devices:
//!
//! - build every workspace (Davidson's `ws` and `ws_av`) from `x0`;
//! - write the map's result into `y` with an `_into` operation
//!   (`contract_into(.., Dest::scaled(y, 1, 0))`), which keeps `y`'s
//!   residency. A map that replaces `y` by an owned result gives `y` that
//!   result's residency, and every later operation on it stages.
//!
//! A different residency is still correct; it stages the blocks that differ,
//! counted, on every operation.
//!
//! # Boundaries
//!
//! - `similar` of a lazy adjoint or a compact diagonal is
//!   [`crate::typed::Error::Unsupported`] with
//!   [`crate::typed::Alternative::Materialize`]: neither is a valid `axpby_into`
//!   destination, and densifying silently would hide a copy. Start from
//!   `x0.materialize()?`; such tensors are still accepted as the source of
//!   `copy_from`/`axpby`.
//! - Errors of the operations (space mismatch, a destination shared with a
//!   clone, …) reach the caller as `krylov::Error::Vector`; NaN or infinite
//!   values are left to krylov's own checks. For a multiplicity-free rule,
//!   `?` converts a solver error into [`crate::typed::Error`]: a vector
//!   error back to itself, any other as [`crate::typed::Error::External`].
//!
//! ```
//!
//! use symtn::krylov::{self, Lanczos, Which, Workspace};
//! use symtn::sector::{charge, U1FusionRule};
//! use symtn::typed::{Dest, ExecContext, GradedSpace, Runtime, TensorMap};
//!
//! let engine = &mut symtn::typed::CpuEngine::serial();
//! let rt = Runtime::new();
//! let v = GradedSpace::new(U1FusionRule, [(charge(0), 3), (charge(1), 2)])?;
//! // H = diag(1, 2, 3) on charge 0 and diag(1, 2) on charge 1.
//! let h = TensorMap::<_, f64>::from_subblock_fn(engine, &rt, [&v], [&v], |_, i| {
//!     if i[0] == i[1] { (i[0] + 1) as f64 } else { 0.0 }
//! })?;
//! let x0 = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v], [], 1)?;
//! let mut op = |engine: &mut (dyn ExecContext + 'static),
//!               x: &TensorMap<U1FusionRule, f64>,
//!               y: &mut TensorMap<U1FusionRule, f64>| {
//!     h.compose(engine, x)?.axpby_into(engine, Dest::overwrite(y))
//! };
//! let mut ws = Workspace::with_capacity(&x0, 5, engine)?;
//! let alg = Lanczos::new(5, 100, 1e-12);
//! let (values, _, _) = krylov::eigsolve(&mut op, &x0, 1, Which::LargestReal, &alg, &mut ws, engine)?;
//! assert!((values[0] - 3.0).abs() < 1e-10);
//! # Ok::<(), symtn::typed::Error>(())
//! ```

pub use ::krylov::*;

use num_complex::{Complex32, Complex64};

use crate::sector::TypedSectorAdmission;
// `Error` is not imported: it would shadow the re-exported `krylov::Error`.
use crate::typed::{
    Dest, ElementwiseExec, ExecContext, FacadeError, ReduceExec, TensorMap, TypedAdjointSpace,
    TypedSpaceModeDispatch, TypedTensorModeDispatch,
};

// One impl per payload dtype: krylov's `Real<D>` comes from a sealed trait,
// and the `f64` norm narrows to it with a plain cast.
macro_rules! vector {
    ($d:ty, $real:ty) => {
        impl<R, S> Vector for TensorMap<R, $d, S>
        where
            R: TypedSectorAdmission,
            R::Mode: TypedTensorModeDispatch<R> + TypedSpaceModeDispatch<R> + TypedAdjointSpace<R>,
            S: ElementwiseExec<R, $d> + ReduceExec<R, $d, Norm = f64, Inner = $d>,
        {
            type Scalar = $d;
            type Error = FacadeError<R>;
            type Context = dyn ExecContext;

            fn similar(&self, engine: &mut Self::Context) -> Result<Self, Self::Error> {
                if !self.is_owned_dense() {
                    return Err(crate::typed::Error::Unsupported {
                        operation: "Vector::similar",
                        alternative: crate::typed::Alternative::Materialize,
                    }
                    .into());
                }
                self.zeros_like(engine)
            }

            fn copy_from(
                &mut self,
                engine: &mut Self::Context,
                x: &Self,
            ) -> Result<(), Self::Error> {
                x.axpby_into(engine, Dest::overwrite(self))
            }

            fn inner(&self, engine: &mut Self::Context, y: &Self) -> Result<$d, Self::Error> {
                TensorMap::inner(self, engine, y)
            }

            fn norm(&self, engine: &mut Self::Context) -> Result<$real, Self::Error> {
                Ok(TensorMap::norm(self, engine, 2.0)? as $real)
            }

            fn axpby(
                &mut self,
                engine: &mut Self::Context,
                a: $d,
                x: &Self,
                b: $d,
            ) -> Result<(), Self::Error> {
                x.axpby_into(engine, Dest::scaled(self, a, b))
            }
        }
    };
}

/// `?` from a solver: a failed vector operation is already the facade's
/// error and comes back as itself; any other solver failure is kept as the
/// source of [`crate::typed::Error::External`].
impl From<Error<crate::typed::Error>> for crate::typed::Error {
    fn from(err: Error<crate::typed::Error>) -> Self {
        match err {
            Error::Vector(err) => err,
            err => Self::External(err.into()),
        }
    }
}

vector!(f64, f64);
vector!(f32, f32);
vector!(Complex64, f64);
vector!(Complex32, f32);
