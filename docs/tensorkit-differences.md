# Differences from TensorKit

TensorKit is the reference for mathematical conventions and public behavior.
[Source correspondences](../symtn/references.md) support individual methods;
this page records intentional differences.

## Scope

- **Tensor primitives.** Applications compose operations into DMRG, TDVP,
  PEPS and other algorithms; symtn supplies no application schedule.
- **Separate symbol authority.** fusion-symbols owns elementary categorical
  data, including product composition. symtn keeps provider types, codecs and admission.
  See [layering](layering.md). Why: each categorical quantity has one
  implementation, with its gauge and caches, and a codec adds only what
  tensor storage needs (labels, `SectorId` numbering, order and admission),
  with no symbol formula.
- **Separate dense backend.** Tenferro owns dense kernels, factorizations,
  devices and execution resources; symtn owns categorical structure and
  layout decisions. Why: the dense layer sees only offsets, strides, shapes and
  coefficients, so every symmetry decision stays in symtn and no operator
  embeds a replacement dense kernel.

## Public API shape

- **One type, `Tensor`.** A `Tensor` is a map from its domain to its codomain,
  `codomain <- domain`. A tensor without a domain is the same type built with
  an empty side: `Tensor::zeros(engine, [&v, &w], [])?`. TensorKit has two
  names for these, `TensorMap` and `Tensor`.
- **Runtime rank.** Rank, sectors and dimensions are values of
  `Tensor<R, D, S>`, not rank type parameters. This accommodates dynamic
  tensor networks without a second static-rank pipeline.
- **Composable operations.** Truncation is factorization, spectrum selection
  (`find_truncated`), then `restrict_leg`. `svd_trunc`, `eigh_trunc` and
  `eig_trunc` are the only compound factorizations, and return exactly that
  composition with its decision. `svd_trunc` and `eigh_trunc` also carry the
  kept set of all factors as one decision, which a derivative rule needs to
  work on the kept positions alone (as MatrixAlgebraKit's rules for the two
  hold their `ind`).
  On a GPU, TensorKit decides on the device and moves the keep mask to the
  host; symtn moves the `K` spectrum values to the host and decides there, so
  the decision has one implementation. Both move `O(K)` values and keep the
  factors on the device. SVD-based null-space selection uses
  `svd_full`, `extend_spectrum`, `Truncation::below` and `restrict_leg`.
  `left_null` / `right_null` remain shape-based.
- **Explicit dtype conversion.** Singular values and Hermitian eigenvalues
  have the payload's real dtype, as in TensorKit, but `u * s` for a complex
  `u` is written with `s.convert::<Complex64>(engine)`: every operation takes
  operands of one dtype, where TensorKit promotes. Likewise a transform of a
  real `s` or `d` under a category with complex coefficients is an error
  until it is converted. Why: a conversion copies the payload, and a copy is
  visible at the call site. The spectra of `eig_vals` are `Complex64` at every
  payload dtype.
- **Engine-first execution.** Every numerical operation takes the caller's
  `ExecContext` as its first argument. Thread count and pinning belong to that
  engine; structural caches are process-wide. Destination methods and
  operation-specific plan/workspace pairs expose reuse costs; eager methods
  are primary. Why: the caller owns every execution resource and symtn stores
  none, so concurrent work holds one engine per thread while sharing tensors,
  and symtn sets no process-wide thread or device configuration.
- **Destination grammar.** `_into` methods take one `Dest` value
  (`overwrite`, `accumulate`, `scaled(out, α, β)`), tenferro's call grammar,
  in place of TensorKit's trailing `(tdst, …, α, β)`; `scale!` and
  `normalize!` are `scale_in_place` and `normalize_in_place`.
- **Norm exponent.** TensorKit's optional `p` in `norm(t, p = 2)` is the
  `op` / `op_with` pair `norm(engine)` / `norm_with(engine, p)`; `normalize`
  and `normalize_in_place` use the 2-norm only, and a `p`-normalization is
  `scale` by `1 / norm_with(p)`. Why: Rust has no default arguments, and
  every caller but the norm tests passes `p = 2`.
- **Reduction accumulator.** `inner`, `tr` and `norm` sum and weight in the
  payload's dtype on every storage. TensorKit's `inner` does too
  (`vectorinterface.jl:114-139`, a `Float32` BLAS `dot` per block or over
  the whole vector), so an `f32` `inner` past `f32::MAX` is infinite in both.
  Three differences remain. symtn sums a dense block in blocks of 1024
  elements over eight lanes and leaves no grouping to the BLAS. Why: the
  rounding error then does not grow in proportion to the block length. The
  sector (or fusion-tree block) partials are added one by one, as TensorKit
  adds its sector partials, so in both the bound also has a term
  (number of partials) · `u`, `u` the unit roundoff of the real dtype.
  `tr` returns the payload type for every provider, while TensorKit's `s`
  starts from `zero(scalartype(t)) * zero(dimscalartype(I))`
  (`linalg.jl:322`), so a `Float32` tensor over a category with `Float64`
  dimensions has a `Float64` trace. Why: one return type per payload.
  And symtn's `norm` sums a block in the real dtype too, while TensorKit's
  per-block `norm(b, p)` is Julia's `generic_norm2` /
  `generic_normp`, which sum in `promote_type(Float64, T)` (Julia 1.12
  `LinearAlgebra/src/generic.jl:563`, `:598`), for every `p ∉ {1, 2}` and
  for a 2-norm of fewer than 32 entries; only longer blocks reach BLAS
  `nrm2` (`dense.jl:107-108`). Why: an `f32` tensor is chosen for speed, and
  an `f64` accumulator halves the SIMD width; the rescaled rescue keeps the
  `f32` range.
- **Nested products.** Provider order and association remain in the Rust type
  and nested `ProductSector` label. TensorKit flattens product association.
  Why: a product rule is itself a category-backed provider, so it is a valid
  factor of another product, and factor order and nesting are part of its rule
  identity.
- **No absorption of `Trivial`.** `Product<Trivial, X>`
  is a rule distinct from `X`, with `ProductSector` labels; TensorKit's
  `Trivial ⊠ X == X`. Why: `⊠` in TensorKit is a function on types, while
  symtn's product is a type constructor, and an absorbing one would need a
  second return type. The product stores the same blocks as `X`, so nothing
  structural is lost; tensors over the two rules do not mix.
- **Trivial spaces.** `ℂ^n` is `GradedSpace::new(Trivial,
  n)`, the space of the pair `[(TrivialIrrep, n)]`; there is no separate `ℂ^n`
  constructor and no `CartesianSpace` (`ℝ^n`), and the categorical scalar is
  `f64` (TensorKit: `Int`), as for every built-in Abelian rule. Why: every
  space is built by `new`, whose argument may be a plain dimension only for
  the rule with one sector; symtn has no self-dual real space type for
  `CartesianSpace` to map to.
- **Narrow index macro.** `network!` builds a `Network` from index
  notation and `contract!` wraps it with `Network::contract`; traces,
  hyperedges, sums and scalar factors are compile errors. Why: the macro is
  syntax for a `Network`, whose labels each join exactly two legs, so a
  structure `Network::new` would refuse is refused at compile time instead.
  `=`, `+=` and `-=` write into an existing tensor through
  `Network::contract_into`; that tensor cannot also be an operand, because
  Rust has no mutable and shared borrow of one tensor at the same time.
  Contract into a new tensor with `:=` first, then add or subtract it.
- **One planar macro.** `planar!` is TensorKit's `@planar` and `@plansor` in
  one: the value of the planar contraction on every rule, which on a bosonic
  rule equals `contract!`'s and on a Fermionic rule is the composition, without
  the supertrace sign. Why: `planar_contract` already costs what `contract`
  costs on a bosonic rule, so a second macro would choose nothing.
  - Labels are identifiers, not integers, so there is no NCON order: factors
    are contracted from left to right and a product in parentheses first, as
    TensorOperations does for labels that are not integers. Why: an order
    hidden in label values has to be decoded by the reader, and a step that
    crosses legs is refused by name.
  - There are no options (`order=`,
    `opt=`, `costcheck=`, `contractcheck=`, `backend=`, `allocator=`): the
    engine, the first argument, owns the backend and the scratch memory.
  - One statement per `planar!`, no `begin … end` block: a Rust block of
    `planar!` calls is the same.
  - The engine expression is evaluated after the operands, so that an operand
    may be computed with the same engine.
  - The destination of `=`, `+=` and `-=` cannot also be a factor, as in
    `contract!`.
  - Scalar factors, sums, `τ` and the planar trace are compile errors that
    name another way to write them.

## Execution and errors

- **Explicit placement.** `place(&mut engine)` moves payloads to the storage
  of the engine's type. Supported device
  methods execute on device; unsupported combinations fail through bounds or
  typed errors. See [backend policy](backend_policy.md). Why: payloads move
  only through `place` and the counted staging of `Mixed` operands, so a
  transfer is never hidden and a missing device implementation is never a
  silent Host fallback.
- **Checked failures.** Fallible methods return `Result`. `qr_compact`,
  `svd_compact` and `eigh_full` reject nonfinite inputs with an `InvalidArgument`
  operation error before factorization on supported storage.
  `normalize` of a zero-norm tensor is `InvalidArgument`; TensorKit scales by
  `inv(0)` and returns NaN entries.
- **Diagonal power.** `diagonal_pow(p)` on a tracked diagonal factor
  is TensorKit's elementwise `sqrt`/`inv` of a `DiagonalTensorMap`, generalized
  to a real `p`, with four differences. A tracked payload is dense, so the
  diagonal is a checked precondition (an off-diagonal entry is
  `InvalidArgument`), not a type. A negative power of a value with
  `|x| < rank_atol` is zero, as TensorKit's `pinv(d; atol = rank_atol)` (an
  `atol > 0` sets its relative tolerance to zero), where `inv(d)` is
  infinite. Through
  such a cut, a first-order tangent records a `Caution` under either policy
  and is never refused, while a cotangent is `GaugeDependentCotangent` under
  `Strict` and a `Caution` under `Broadened`; TensorKit's `rrule` returns an
  infinite derivative. Only a real diagonal is accepted; TensorKit applies `sqrt.` to
  complex data. A negative value with a non-integer `p` is `InvalidArgument`,
  as Julia's `DomainError`. On Host storage `diagonal_pow` takes a compact
  diagonal and has no cut: for a real scalar type a negative power of an
  exact zero is the IEEE result, as `inv(d)`. For a complex scalar type
  the value is raised as a real number, so a zero gives `+∞ + 0i`, where
  Julia's `inv(0.0 + 0.0im)` is `NaN + NaN·im`. The other refusals are the
  tracked ones.
- **Distinct `flip` legs.** Repeated legs are `InvalidArgument` before provider
  queries. `twist` applies one factor per occurrence. Why: `flip` is not an
  involution (flipping a leg twice scales each block by `χ_a·θ_a` or
  `θ_a·χ̄_a`), so a repeated leg has no single meaning.
- **Compiled traces are cached.** A fusion-aware trace over canonical
  structures keeps its compiled terms in the completed-transformer cache, so
  a warm trace is one lookup in every fusion style. TensorKit's
  `_trace_permute!` looks up `fsbraid` per fusion block on every call and
  recomposes Unique traces per tree (`NoCache`). Without the entry, a warm
  trace reads every fusion group, or recomposes every Unique block, on each
  call; see [the benchmark record](../benchmarks/history/compiled-trace-cache-2026-10-28.md).
- **Contraction routes are cached.** An ordinary multiplicity-free
  contraction or composition over canonical structures keeps its resolved
  route (Core, `copyC` or the transformed `DynamicTree` artifact) and its
  output space in the completed-transformer cache, so a warm call skips the
  output space, the candidate walk, the `copyC` temporary and the core-plan
  assembly. TensorKit's
  `blas_contract!` re-derives them on every `tensorcontract!` (and `mul!`
  its block pairing on every call) and caches only the tree transformers.
  Planar and checked Generic contractions plan per call.
- **Regrouped Trivial operands are copied.** TensorKit's
  `has_shared_permute(::TensorMap)` passes a `Trivial` contraction operand
  whose requested index grouping is a stride-fusable regrouping of its
  stored one to BLAS in place. symtn borrows an operand only when its
  space already is the core layout, so such an operand is copied once
  (`∏ dᵢ` elements), a constant factor beside the GEMM. Why: a branch on
  `Trivial` would dispatch on one symmetry; the general invariant (a stored
  block byte-identical to the core block with unit coefficient) is not
  specific to it.
- **Checked fermionic contraction.** On Host storage, checked Generic
  contraction fuses the twist θ of dual contracted legs into the
  source-transform scales instead of a separate `twist!` pass over a copied
  operand, and `planar_contract` issues no θ or R queries. Why: the fused
  scale needs no operand copy and no additional payload pass, and a planar
  contraction has no crossing, so no braid or twist applies.

## Conventions

- **Storage versus observable order.** Blocks use `SectorId` order, and the
  trees inside a block follow TensorKit's `fusiontrees` nesting with external
  sectors in that order and inner lines in the provider's channel order.
  Truncation
  ties and identity/isometry bases use the semantic ordering described in
  [sector compatibility](sector_id_compatibility.md), including its SU(N)
  inner-line exception. Why: a `SectorId` is rule-local and codec-dependent,
  so storage may follow it, while results a caller observes follow semantic
  labels and do not change with the codec.
- **AnyonWiki gauge.** A `CategoryRule` over a `TableCategory` serves table values unconverted. Fibonacci
  matches TensorKit; Ising differs by the vertex gauge `u^{σσ}_ψ = −1` and
  object order (`1, ψ, σ` versus `I, σ, ψ`), so `object(1)` is `ψ` and `object(2)` is `σ`. TensorKit is a
  gauge-equivalence oracle for those tables.
- **Table certificates.** A table `CategoryRule` forwards fusion-symbols' braiding style
  and trivial-associator certificate. Anyonic tables require explicit braids
  or crossing-free `transpose`, `compose`, `compose_into` and `planar_contract` where symmetric
  braiding is required; see
  [provider boundaries](provider_interface.md#current-typed-api-boundaries).
  Why: the associator certificate decides whether a direct permutation is
  valid and the braiding style whether a crossing is defined, and both are
  categorical data that fusion-symbols owns.
