# symtn design

symtn supplies symmetric tensor primitives. Applications own their algorithm
and operation schedule; symtn owns categorical semantics and reduced-block
structure. [Layering](layering.md) records the crate and dependency boundaries.

## Public model

`Tensor<R, D, S>` is a map `codomain <- domain`: `R` is the provider,
`D` the payload scalar, and `S` the storage (Host by default). Rank, sectors
and degeneracy dimensions are runtime values. A `GradedSpace<R>` describes
one leg by sector labels, degeneracies and duality.

Only symmetry-allowed reduced blocks are stored. Physical dimensions include
quantum-dimension weights; degeneracies count stored degrees of freedom.
Axes are zero-based, codomain first and domain second. Moving a leg across
that split dualizes it. See [TensorKit's manual](https://docs.juliahub.com/General/TensorKit/stable/)
for the tensor-map and fusion-category theory.

Every numerical operation takes the caller's execution context, an engine, as
its first argument. The caller owns the engine; symtn stores none. Reusable
scratch lives in that engine. The structure caches are process-wide
([`symtn::cache`](../symtn/src/cache.rs)). The network plan cache is one
process-wide store in `symtn-network`; the idle network workspaces live in the
engine that ran them. Storage selects Host or CUDA kernels through sealed
operation-family traits, independently of the provider's multiplicity-free or
checked Generic admission mode; `symtn::bounds::TensorStore` bundles the
families every storage has into one bound. See [`symtn/src/typed.rs`](../symtn/src/typed.rs)
for dispatch and per-operation bounds.

## One operation's path

```text
Tensor method and argument validation
  -> provider admission, fusion trees and reduced-block layout
  -> structural transforms and dense jobs
  -> symtn-dense -> Tenferro, or structural movement through Strided
  -> result tensor or validated destination
```

`FusionTreeKey` identifies a basis state by uncoupled sectors, coupled sector,
dual flags, inner lines and vertex multiplicities. Equality checks all five;
a cached hash does not replace identity. Keys retain their immutable tree
arena. `BlockStructure` combines tree identities with degeneracy shapes,
strides and offsets. Equal element counts alone do not imply equal layouts.

`TreeTransformStructure` contains layout moves and recoupling coefficients,
without tensor payload. Replay performs direct moves, and per lane tile a
pack, a product with the recoupling coefficients and a scatter.
Contraction may need operand and output transforms around its block product.
These steps stay inside one public operation.

## Factorization

Dense factorization groups the tensor into coupled-sector matrices and
delegates the dense problems to Tenferro. On the native (colmat) provider, the
Host batches are the exception: every compact and full SVD, compact QR,
full QR, compact and full LQ batch, the `left_null` and `right_null` bases, both
polar decompositions, `exp`, the inverse
(direct-region, matricized and Checked Generic inputs, all of which
submit their sector matrices as one batch; LQ and `right_null` read each
block's transpose, a lazy adjoint's LQ runs its parent blocks through
the QR batch, and a lazy adjoint's full SVD its parent blocks through the
full SVD batch), values-only SVD, the SVD stage of the
pseudo-inverse, every Hermitian eigendecomposition (full and values-only,
over all three input routes) and the general eigendecomposition (full and
values-only), and the left solve `A \ B`
(`A_c X_c = B_c` of every nonempty sector). For these, symtn's block kernel spreads the blocks over the engine's lanes inside
the engine's guarded linalg entry and calls tlinalg (Tenferro's colmat provider)
per block; compact QR, compact and full LQ, full QR, the `left_null` and
`right_null` bases, compact and full SVD, full EIGH, the left and right polar
factors, `exp`, the inverse and the left solve write each block's factors into the
operation's preallocated output (`factorize_batch_into`; full LQ's
triangular factor and the `right_null` basis through one packed scratch,
transposed once), as
TensorKit writes each block of its `initialize_output` result in place,
except the pseudo-inverse's SVD, which keeps per-block factors as
TensorKit's `pinv` does;
see [backend policy](backend_policy.md#parallel-execution). The multiplicity-free Host
direct-region and CUDA routes for dense compact QR/SVD and full EIGH use
`CompactFactorPlan` as the per-call, placement-neutral authority for bond
spaces, factor layouts and sector routes. For sector matrix shape `(m, n)`,
the compact bond has `min(m, n)` degeneracy; zero-rank routes are skipped.
Every input is a canonical coupled-sector layout, so the multiplicity-free
Host routes read its regions in place and publish factors positionally: a
canonical layout enumerates each side's trees by that side's fusion walk, so
the factors list the source's trees in the source's order. A lazy adjoint is
a `FusionOperand` orientation over its parent's storage, never an input
layout. Checked Generic QR builds factors through its own checked
staging path.

This is the output-initialization/per-block split of TensorKit
`src/factorizations/matrixalgebrakit.jl:initialize_output` and `foreachblock`;
QSpace's `Source/mpsortho.cc:SVD_Data::blockSVD` and
`Source/QSpace.cc:EigenSymmetric` provide the grouped SVD/EIGH counterparts.
QSpace has no symmetric-tensor QR counterpart. See
[references](../symtn/references.md) and the
[cross-storage factor-space test](../symtn/tests/typed_cuda_single_precision_factorizations.rs).

An owned Host compact diagonal on `V <- V` bypasses the plan and dense
executor for QR, returning both factors in compact storage with `W = V`,
including dual orientation, for multiplicity-free and checked Generic
providers; see the `Tensor::qr_compact` rustdoc in
[`factorize/api.rs`](../symtn/src/typed/factorize/api.rs).

Truncation is a separate composition: factorize, inspect the spectrum with
`diagview`, select with `GradedSpace::find_truncated`, then `restrict_leg`.
The application chooses the error budget and retained space.

`svd_trunc`, `eigh_trunc` and `eig_trunc` are the truncation entries of the
SVD and of the two eigendecompositions, and return exactly that composition:
the cut factors, the kept states and the truncation error of one decision.
They are the only compound factorizations, and one implementation of the
decision and of the cut serves all three. The states are ranked by magnitude,
so an eigendecomposition keeps large negative and complex eigenvalues too. The
error is the weighted norm of the discarded values; for `eig_trunc` of a
tensor that is not normal this is not the residual of an approximation.

`svd_trunc` and `eigh_trunc` also carry what the composition cannot provide at
reference cost: the kept set of all factors as one decision. A reverse rule
built from tracked operations needs it statically to multiply on the `p` kept
positions alone (`O(m n p)` and `O(n² p)`, MatrixAlgebraKit's pullbacks with
their `ind`), while separate `restrict_leg` calls do not tell it that they cut
one decomposition. The composition stays valid; its reverse mode is the
pullback of the whole decomposition on zero-filled cotangents, `O(m n k)` and
`O(n³)`. One recorded operation serves both entries: it holds the full factors
and the kept set, restricts tangents and embeds cotangents, and each
factorization adds only its pullback on the kept positions. When nothing is
discarded the kept factors are the full ones: the operation holds them once
and its rules are the whole decomposition's. On device storage
the decision is the host's: a truncation entry downloads only the `K` singular
values or eigenvalues, decides on the host and restricts the factors on the
device.

## Reuse and placement

Ordinary eager methods are the primary API. A compact diagonal stores its
spectrum; a lazy adjoint retains its parent. Methods either exploit that
representation, take their documented materialization route, or reject it.
`dense_data` does not silently expand a compact diagonal: use `materialize`.
See the [complexity policy](complexity_parity_policy.md).

Destination methods expose output reuse and validate layout, aliasing and
ownership. They do not provide general transactional rollback after execution
starts; each method documents its error guarantees.

`StackedTensor` is an expert fixed-stride representation of homogeneous
members, not a required container for ordinary operations. Host and CUDA
stacks contract by plain methods with the names of `Tensor` (`contract`,
`compose`, `contract_into`): the route comes from the structure cache the
eager contraction uses, and the scratch from the caller's engine. The core
submits one member's block jobs with the member count and strides, so neither
its work list nor its kept scratch grows with the members; the dense kernel
chooses the member order and the lanes. Host and
CUDA stacks have `eigh_full` in the same form: it derives its routes per call,
as eager does, and returns the stacks `d` and `v`; `diagview` reads the
eigenvalues, one flat buffer per sector. Both also have `qr_compact`,
`qr_full`, `lq_compact`, `lq_full`, `left_null`, `right_null`, `svd_compact`,
`svd_full`, `svd_trunc`, `left_polar`, `right_polar`, `pinv`, `svd_vals`,
`eigh_vals`, `eigh_trunc`, `inv`, `solve`, `exp`, `eig_full`, `eig_vals` and
`eig_trunc`. The values-only methods
form no vectors and return flat spectra as `diagview` does; on CUDA one
download brings the values of all sectors and members. The products of a polar
decomposition are part of its solver job on the Host, so they run on the
solver's lanes; on CUDA they follow the solves, split between grouped and
vendor GEMMs as a contraction's core step is. Those of `pinv` are one GEMM
batch with the member count and strides on the Host, and split the same way on
CUDA. `exp` chooses its algorithm per member, as the eager one does per
tensor. Every one of them takes the leg roles of its `Tensor` form: the
members' current split is read in place, and any other is one permute of all
members, by the transform a stacked contraction uses, before the factorization.
`svd_trunc`, `eigh_trunc` and `eig_trunc` decide every member alone
and cut all of them to one bond, the union of the kept states: members with
different bonds would not be a stack. On CUDA an eager factorization is the
stacked one of a single member: both run one device core over a list of
(coupled sector, member) jobs.

There is no general public work graph or symtn-owned second CPU scheduler.

Moving a whole tensor between storages is an explicit `place(&mut engine)`
call; the engine type fixes the destination storage. An operation on `Mixed`
operands stages only the blocks it reads from another device, inside the
operation and counted by the transfer statistics. Unsupported
combinations fail through trait bounds or typed errors. Placement and
resource costs are in the [backend policy](backend_policy.md).

## Source map

| Concern | Source |
| --- | --- |
| Public operations and dispatch | [`symtn/src/typed.rs`](../symtn/src/typed.rs) and its `typed/` modules |
| Execution lanes and engine scratch leases | [`symtn/src/engine_lease.rs`](../symtn/src/engine_lease.rs) |
| Network plan cache | [`symtn-network/src/plancache`](../symtn-network/src/plancache/) |
| Providers | [`symtn-sectors`](../symtn-sectors/) |
| Spaces, trees and block layouts | [`symtn-core`](../symtn-core/) |
| Transform and contraction execution | [`symtn-operations`](../symtn-operations/), [`symtn-tensors`](../symtn-tensors/) |
| Factor-space authority | [`symtn-matrixalgebra`](../symtn-matrixalgebra/) |
| Dense adapter | [`symtn-dense`](../symtn-dense/) |
| Network planning and execution | [`symtn-network`](../symtn-network/) |
