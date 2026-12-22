# Krylov methods on tensors

Feature `krylov` implements `krylov::Vector` for supported
`TensorMap<R, D, S>` with `D = f32, f64, Complex32, Complex64` on every
storage `S`: Host, a CUDA device (`CudaStorage`) and a payload split between
the Host and devices (`Mixed`), the last two with feature `cuda`. Import
`symtn::krylov` to use the exact trait version symtn implements.

The vector adapter maps `similar` to `zeros_like`, copying and `axpby` to
`axpby_into`, and scalar products/norms to `inner` / `norm(2.0)`. They use
quantum-dimension weights, matching the full tensor's Frobenius product.
`axpby` with zero destination coefficient overwrites without reading it.
Only `similar` allocates a payload.

On a device or `Mixed` payload each operation runs where the blocks lie.
`similar` keeps the receiver's residency, `copy_from`/`axpby` keep the
destination's and stage only the source blocks that lie on another device,
`inner` stages `y`'s blocks that lie elsewhere than the receiver's and
downloads per-tile partial sums, and `norm` moves no payload; the
weighted sum runs in global block order whatever the residency. On `Mixed`
each operation also builds an O(#blocks) staging plan and pays a fixed cost
(a scoped thread per working part when more than one part works), which
dominates for small payloads: keep a small vector on one device.

All workspace and returned vectors are `similar` to the vector they are
built from. To keep a solve free of transfers between devices, build every
workspace (Davidson's `ws` and `ws_av`) from `x0`, and write the map's result
into `y` with an `_into` operation (`contract_into(.., Dest::scaled(y, 1, 0))`),
which keeps `y`'s residency. A map that replaces `y` by an owned result gives
`y` that result's residency; the solve stays correct but stages on every
operation.

The vector context (`Vector::Context`) is `dyn ExecContext`: the caller's
execution context, the same one every symtn operation takes (its engine).
Pass `&mut engine` as the first argument of each solver and of
`Workspace::with_capacity`; krylov forwards that one borrow to every vector
operation and to the linear map, so the operations the map composes run on
the caller's engine. symtn neither creates nor stores an engine, so
the solver runs on the caller's engine and threads.

For `eigsolve`, `exponentiate`, `linsolve` and Arnoldi solvers, a linear map
is a closure
`FnMut(&mut (dyn ExecContext + 'static), &TensorMap<R, D, S>, &mut TensorMap<R, D, S>) -> Result<(), FacadeError<R>>`
that runs on the context it receives rather than capturing one. A closure
annotates that argument as `&mut (dyn ExecContext + 'static)`, the type
krylov passes; a plain `&mut dyn ExecContext` annotation does not satisfy the
solver's bound. Bind the context as `&mut dyn ExecContext` before the call,
since a `&mut CpuEngine` is not coerced into a generic solver argument.
`svdsolve` also needs an adjoint and uses a caller-defined `AdjointMap`.
See the [adapter and example](../symtn/src/krylov.rs) and
[vector tests](../symtn/tests/krylov_vector.rs); solver theory belongs in the
[krylov documentation](https://docs.rs/krylov).

## Boundaries

- An engine that cannot run the vectors' operations (a CUDA engine for Host
  vectors, a broken CPU pool, a `HeteroEngine` without the engine of one of a
  `Mixed` vector's devices) is refused with the typed error of every other
  value operation on that storage.
- `similar` rejects compact diagonals and lazy adjoints with
  `Unsupported { operation: "Vector::similar", alternative: Materialize }`.
  Materialize the initial vector explicitly. They remain valid copy/axpby
  sources.
- Operation errors become `krylov::Error::Vector`; krylov checks nonfinite
  values. `?` converts a `krylov::Error<symtn::typed::Error>` back into
  `symtn::typed::Error`: `Vector(e)` to `e`, any other failure to
  `Error::External` with the krylov error as its source.
