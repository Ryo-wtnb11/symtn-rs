# symtn

`symtn` is the public facade crate of symtn. Ordinary applications import
`GradedSpace`, `Tensor`, `CpuEngine` and `Truncation` from the crate root,
and the built-in symmetries such as `U1` from `symtn::sector`;
`Trivial` is the rule of tensors without symmetry, as in TensorKit (spaces
`ℂ^n`). The bounds of generic functions are in
`symtn::bounds` and the causes an `Error` carries in `symtn::error`. Every
public item has exactly one path.

A `Tensor` is a map from its domain to its codomain, `codomain <- domain`. A
tensor without a domain is the same type built with an empty side:
`Tensor::zeros(engine, [&v, &w], [])?`. TensorKit has two names for these,
`TensorMap` and `Tensor`.

Start with the examples below. The main
`Tensor` operations are:

| Task | Methods |
| --- | --- |
| Construct | `from_subblock_fn`, `from_array`, `zeros`, `isomorphism`, `isometry`, `rand_with_seed`, `diagonal` |
| Reorder and orient legs | `permute`, `transpose`, `repartition`, `braid`, `twist`, `flip`, `adjoint` |
| Combine | `compose`, `contract` with `ContractSpec`, `planar_contract` (anyons), `otimes`, `add`, `sub`, `scale`, `axpby` |
| Reduce and inspect | `trace_pairs`, `tr`, `inner`, `norm`, `blocks`, `subblocks`, `diagview` |
| Factorize | `qr_compact`, `lq_compact`, `svd_compact`, `svd_trunc`, `left_polar`, `left_null`, `eigh_full`, `eigh_trunc`, `eig_full`, `eig_trunc` |
| Matrix functions | `exp`, `map_diagonal`, `diagonal_pow`, `inv`, `pinv`, `solve` |

Every numerical operation takes the caller's engine first; each `_into`
variant writes into an existing tensor through a `Dest`.

For index notation and network planning, add `symtn-network` and run its
[contract example](../symtn-network/examples/contract.rs). Mathematical conventions
are in [tensor-map mathematics](src/mathematics.md).

The host provider is Tenferro's colmat-backed CPU stack (`cpu-faer`); see the
[backend policy](../docs/backend_policy.md). `cuda` adds the typed CUDA surface. `Lie::su2()` is the SU(2) rule and
`Lie::su(n)?` the SU(N) rule for `n >= 3`; `Lie::multiplicity_free` and
`Lie::generic` take the `GroupId` of any group. `Lie` uses
fusion-symbols categories of every simple type, A–G, their products, tori and U(n),
labelled by fusion-symbols' `LieIrrep` with explicit `GroupId` global forms, both
re-exported from `symtn::sector`. The feature `cgc-gen`, on by default, serves
groups with any simple factor other than A1, B1, C1 or D2. Turn it off with
`default-features = false, features = ["cpu-faer"]`; constructing such a group
then fails with `LieRuleError::MissingFeature`.
A rule from `Lie::multiplicity_free` serves multiplicity-free groups (SU(2), U(2), tori, D2 and their products) on the
multiplicity-free tensor pipeline, CUDA included, with a physical carrier
basis for dense conversion (TensorKit's descending-`m` SU(2) order per
rank-one factor). The [provider interface](../docs/provider_interface.md) lists
the supported groups.
Contraction-order planners (`GreedyDenseOptimizer`, the `omeco` feature) belong to `symtn-network`.

The `krylov` feature makes `Tensor` on every storage (Host, CUDA, `Mixed`) a vector of the
[krylov](https://docs.rs/krylov) crate (re-exported as `symtn::krylov`), so
`eigsolve`, `exponentiate` and `linsolve` run directly on tensors, on the
caller's execution context (`dyn ExecContext`, krylov's vector context), with closures as linear maps (`svdsolve` takes a user type implementing
`AdjointMap`); the [krylov notes](../docs/krylov.md) give residency and
cost, and the `symtn::krylov` module documentation records the TensorKit
counterpart of each vector operation.

## Examples

Each example covers one topic, prints its results and asserts its key
invariants. Run a Host example with `cargo run -p symtn --example NAME`.

- [spaces](examples/spaces.rs): no symmetry (`ℂ^n`), U(1), Z_3, fermion-parity, SU(2), CU(1) and product spaces, and Fibonacci anyons; `dual`, `fuse`, `oplus`, `dim`, `degeneracy`.
- [tensors](examples/tensors.rs): construction, blocks and fusion trees, scalar conversion, plain arrays in the physical basis (no symmetry, and the SU(2) Heisenberg operator).
- [rearrange](examples/rearrange.rs): `permute`, `transpose`, `repartition`, `adjoint`, `flip`, and fermionic `braid` and `twist` signs.
- [contract](examples/contract.rs): `contract` with `ContractSpec`, `compose`, `otimes`, `contract_into` with `Dest`, traces, inner products and norms; `planar_contract` for anyons.
- [factorize](examples/factorize.rs): QR, LQ, SVD, polar, null space, Hermitian and general eigendecompositions.
- [truncate](examples/truncate.rs): `svd_trunc` under rank and error policies, `find_truncated` + `restrict_leg`, `embed_leg`; a complex tensor and its real `s`.
- [matrix_functions](examples/matrix_functions.rs): `exp`, a square root by `map_diagonal`, `inv`, `pinv`, `solve`.
- [threads](examples/threads.rs): a `CpuEngine` over a `Pool` with a `ProcBind` and a `CpuBatchPolicy`, and one engine per thread.
- [errors](examples/errors.rs): matching typed errors, a cause recovered by its type, and `Unsupported` with `Alternative::Materialize`.
- [autodiff](examples/autodiff.rs) (`--features autodiff`): `grad`, `jvp`, a Hessian-vector product, and a gradient through `svd_trunc` and `diagonal_pow`.
- [krylov](examples/krylov.rs) (`--features krylov`): `eigsolve` and `linsolve` with a closure map.
- [cuda](examples/cuda.rs) (`--features cuda`, needs a device): `place`, device `compose` and `svd_trunc`, compared with Host.
- [symtn-network contract](../symtn-network/examples/contract.rs): an MPS environment update with `contract!`, `network!`, `Network::plan` and a `Sliced` plan.
