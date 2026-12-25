# symtn product overview (draft)

> **Status: draft for review.** This page restates facts already written in the
> repository's README, design documents and contributor instructions, and links
> to each source. It sets no new policy and makes no product commitment. Where it
> differs from a linked source, the source is right. Statements were not checked
> against the code or by tests, so this page is not evidence of a capability.

## What symtn is

symtn provides symmetric tensors in Rust, following TensorKit.jl's conventions:
graded spaces, tensor maps, transformations, contraction and factorization.
Applications compose these primitives into algorithms such as DMRG, TDVP and
PEPS. ([README](../README.md))

Two crates are named for direct use
([README](../README.md#status-and-installation)):

| Crate | Use |
| --- | --- |
| `symtn` | Ordinary applications |
| `symtn-network` | Labeled tensor networks and network planning |

The other workspace crates and what each owns are listed in
[Layering](layering.md#2-symtn-this-repository).

## What symtn does not provide

The [README](../README.md) excludes:

- application algorithms or schedules;
- its own dense kernels (Tenferro executes them) or elementary symbol tables
  (fusion-symbols supplies them);
- an einsum-string parser; `contract!` and `Network` take labels;
- static-rank tensor types; tensor rank is a runtime value;
- a silent Host fallback for a device operation.

## Documented capabilities

The [crate guide](../symtn/README.md) lists the `TensorMap` operations in these
groups: construct, reorder and orient legs, combine, reduce and inspect,
factorize, and matrix functions. It also links runnable examples.

| Area | Documented scope | Source |
| --- | --- | --- |
| Host execution | Tenferro's faer-backed CPU stack (`cpu-faer`) | [Backend policy](backend_policy.md#selection) |
| CUDA execution | Feature `cuda`. Host is the broadest path, and a missing device implementation is described as a compile-time boundary or a typed error. See the limits below. | [Backend policy](backend_policy.md#storage-and-capability-bounds) |
| Symmetries | Trivial, U(1), Z_N, fermion parity, CU(1), Lie groups, products and application-defined categories. Lie groups with simple factors other than A1, B1, C1 and D2 need feature `cgc-gen`. | [Layering](layering.md#1-symbol-layer-fusion-symbols-crate), [crate guide](../symtn/README.md) |
| Krylov solvers | Feature `krylov` | [Krylov integration](krylov.md) |
| Automatic differentiation | Feature `autodiff`; see its example | [Crate guide](../symtn/README.md#examples) |
| Contraction order | Greedy by default; feature `omeco` adds other searches | [Contraction order](contraction_order.md) |
| Saved spaces and tensors | Byte format, container version 1, for Host storage. Any other version is rejected. The document makes no promise that later versions will read these files. | [Persistence](persistence.md#container-version-1) |

The rows are independent. They do not mean that every symmetry, scalar, storage
and operation can be combined.

### Limits on CUDA combinations

- Device operations require `f64` categorical coefficients. Operations on
  tables with complex symbols are Host-only; uploading such a payload does not
  enable device operations.
  ([Backend policy](backend_policy.md#storage-and-capability-bounds))
- **Unresolved conflict between documents: checked Generic rules on CUDA.**
  Checked Generic is the admission mode that fusion with outer multiplicity
  requires.
  - The [backend policy](backend_policy.md#storage-and-capability-bounds) and
    the [provider interface](provider_interface.md#outer-multiplicity) list
    device operations for these rules.
  - The same provider interface also says, under
    [Current typed API boundaries](provider_interface.md#current-typed-api-boundaries),
    that the device operation bounds exclude checked Generic execution. Its
    [Lie-group text](provider_interface.md#the-provider-traits) says that CUDA
    execution is provided only in multiplicity-free mode.

  This page does not decide which statement is current. Do not rely on it for
  checked Generic support on CUDA.

## Design statements in the documents

These describe the design. They were not verified here.

- **Caller-owned engines.** Every numerical operation takes the caller's engine;
  symtn stores none. ([Design](design.md#public-model))
- **Explicit placement.** Moving a whole tensor between storages is an explicit
  `place` call. An operation on `Mixed` operands stages only the blocks it reads
  from another device, and counts them.
  ([Design](design.md#reuse-and-placement))
- **TensorKit as reference.** TensorKit is the reference for mathematical
  conventions and public behavior; intentional differences are recorded.
  ([Differences](tensorkit-differences.md))

## Rules for development

These are instructions to contributors and agents. They are not product
guarantees, and this page does not show that they are met.

- Keep the public API as small symmetric tensor operations that applications can
  compose. ([AGENTS.md](../AGENTS.md))
- For a capability claim, point to the implementation and to a focused test or
  benchmark. ([Repository rules](../REPOSITORY_RULES.md)) This draft links
  documents only, so it does not yet meet that rule.

## Status and license

symtn is under active development, and its public API is not yet stable. The
README shows how to depend on the Git repository.
([README](../README.md#status-and-installation))

It is licensed under Apache-2.0 or MIT, at the user's option. The README asks
research users to cite TensorKit and QSpace; this does not add a license
condition. ([License](../README.md#license), [citation](../README.md#citation))

## Not found in the documents linked above

"Not found" does not mean "undecided": a decision may exist elsewhere. Whether
one exists is unknown for each item. The backend policy was read only in part.

- target users beyond "applications", and their priorities;
- a roadmap, release schedule or criteria for a stable API;
- a versioning, deprecation or compatibility policy for the API;
- a support period, response time or support channel;
- a list of supported operating systems and hardware;
- product-level performance targets;
- who approves changes to the product scope.
