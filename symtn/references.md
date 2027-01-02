# Provenance and references

Upstream source coordinates for the semantic claims made by `symtn`'s public
rustdoc. The rustdoc keeps the semantic anchor (the TensorKit /
MatrixAlgebraKit API name and the behavioral claim); the exact `file:line`
provenance lives here, against the pinned revisions below, so the docs never
carry coordinates that can silently rot.

Scope: public items of `symtn`, and the `contract!` and `planar!` macros of
`symtn-network`, whose rustdoc carries an upstream semantic claim. Private and `pub(crate)` rustdoc keeps its inline
coordinates (implementation-facing, reviewed with the code).

## Pinned upstream revisions

Coordinates whose revision column names TensorKit 0.17.0, TensorKitSectors
0.3.4, or MatrixAlgebraKit 0.6.9 are line numbers in these exact trees
(immutable Julia package installs; the path slug is derived from the
`git-tree-sha1`, so the on-disk tree cannot drift from the pin). The physical
conversion rows use the separate current-source audit pins recorded in their
subsection below.

| Upstream | Version | git-tree-sha1 | Local tree |
| --- | --- | --- | --- |
| TensorKit.jl | 0.17.0 | `025081058ed953b53aeea9bb8bdbdf241a1fa54f` | `~/.julia/packages/TensorKit/jCjQQ` |
| TensorKitSectors.jl | 0.3.4 | `bb54ef851826493b1ec37fd6a9a9ec573ccd5373` | `~/.julia/packages/TensorKitSectors/JS0fj` |
| MatrixAlgebraKit.jl | 0.6.9 | `0f958855fc2efdc59f1b6a5a066ee3026e87edb3` | `~/.julia/packages/MatrixAlgebraKit/AbU5a` |

Version/tree-sha1 pairs resolved from the local package installs'
`Project.toml` plus the General registry's `Versions.toml` (slug recomputed
with `Base.version_slug` to confirm the correspondence).

MatrixAlgebraKit is pinned for the factorization *names* the rustdoc anchors
to (`svd_compact`, `qr_compact`, `DiagonalAlgorithm`, ...); every `source`
path below that mentions MatrixAlgebraKit behavior
(`factorizations/matrixalgebrakit.jl`, `factorizations/diagonal.jl`) is a
TensorKit file wrapping it. `tensors/tensoroperations.jl` and
`tensors/vectorinterface.jl` are likewise TensorKit's implementations of the
TensorOperations / VectorInterface interfaces.

### Physical-dense executable oracle

The physical-dense SU(2) fixtures were executed with Julia 1.11.6,
TensorKit 0.16.3 (`git-tree-sha1`
`74461ab2eee572c2b4b2ea486a716d118825f642`, local package tree
`TensorKit/Lo4KY`) and TensorKitSectors 0.3.6 (`git-tree-sha1`
`334a0ed5a0a0088a2b6fe7a39f78dda928038d85`, local package tree
`TensorKitSectors/LXgpR`). The reduced fusion-tree scalar was Julia `Float64`
and `convert(Array, tree)` returned dense `Float64`. The executable SU(2)
carrier order was descending `m = j, j - 1, ..., -j`.

That executed environment is separate from the immutable current-source audit
pins:

- TensorKit 0.17.1, commit
  `64430c522c7da3c13c8376fc9734a8ecc054a324`, tree
  `913daeb8110047c283cf08423f78655df8167c96`;
- TensorKitSectors 0.3.9, commit
  `67d342a130bd9e31caf3eccbf9ca46ec8b088556`, tree
  `9f536263310aae90df175337d586a1655104aae3`.

The former defines expansion/projection in
`src/tensors/abstracttensor.jl:730-790` and recursive fusion-tree arrays in
`src/fusiontrees/fusiontrees.jl:272-339`; the latter defines the descending
SU(2) basis in `src/irreps/su2irrep.jl:72-86`. The six sampled SU(2)
dual/bent-leg entries and the nonzero count (365) hardcoded in
`symtn/tests/physical_dense.rs` were reproduced with Julia 1.11.6 and
TensorKit 0.17.1 (main `f87ca7f`) `convert(Array, t)`; the remaining
physical-dense expectations are in-test closed forms.

## Coordinates

`source` paths are relative to the upstream package's `src/`. Rows flagged
**divergence** in the note provenance a documented deliberate difference —
the full semantic statement stays in the rustdoc; only the coordinate lives
here.

A struct's row also covers its documented public fields. A source with no line
range is a deliberate name-only row: the claim has no single defensible
upstream location (the note says why).

| Item | Upstream component | Revision | Source | Note |
| --- | --- | --- | --- | --- |
| `Tensor::axpby` | TensorKit | 0.17.0 | `tensors/vectorinterface.jl:67-99` | divergence: TK computes `β*ty + α*tx` (first coefficient on the *second* argument); symtn's `alpha` belongs to `self`; named `axpby`; `add` takes no coefficients, so a ported call with them fails to compile |
| `Tensor::add`, `Tensor::sub` | TensorKit | 0.17.0 | `tensors/linalg.jl:7-10` | `Base.:+` and `Base.:-`; difference: TK's unit coefficient is `One()`, symtn's are the numbers 1 and -1, so a complex entry with an infinite or NaN part can also get a NaN in its other part |
| `Tensor::adjoint` | TensorKit | 0.17.0 | `tensors/adjoint.jl:19` | `Base.adjoint` returns the lazy `AdjointTensorMap` wrapper (struct at 9-12) |
| `Tensor::braid` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:331-342` | |
| `Tensor::compose` | TensorKit | 0.17.0 | `tensors/tensoroperations.jl:388-420` | fermionic supertrace twist applied only in `blas_contract!`, never in `mul!` |
| `Tensor::compose` | TensorKit | 0.17.0 | `tensors/linalg.jl:38-42` | categorical composition `compose` behind `A * B` |
| `Tensor::contract` | TensorKit | 0.17.0 | `tensors/tensoroperations.jl:119-146` | `TO.tensorcontract!` and its explicit `pAB` output permutation |
| `Tensor::dense_data` | TensorKit | 0.17.0 | `tensors/tensor.jl:10-35` | `TensorMap`'s flat `data` vector — the coupled-sector matrix layout symtn's storage claims equivalence with |
| `Tensor::inner` | TensorKit | 0.17.0 | `tensors/linalg.jl:255` | TensorKit exposes the same inner product as `LinearAlgebra.dot` |
| `Tensor::eig_full` | MatrixAlgebraKit | 0.6.9 | `interface/eig.jl:12-33` | |
| `Tensor::eig_vals` | MatrixAlgebraKit | 0.6.9 | `interface/eig.jl:140-158` | |
| `Tensor::eigh_full` | MatrixAlgebraKit | 0.6.9 | `interface/eigh.jl:14-37` | |
| `Tensor::eigh_vals` | MatrixAlgebraKit | 0.6.9 | `interface/eigh.jl:144-162` | |
| `Tensor::exp` | TensorKit | 0.17.0 | `tensors/linalg.jl:44` | `exp` copies, then calls `exp!` |
| `Tensor::exp` | TensorKit | 0.17.0 | `tensors/linalg.jl:420-427` | `exp!`: `domain == codomain` check, per-block dense exponential |
| `Tensor::exp` | TensorKit | 0.17.0 | `tensors/diagonal.jl:383-390` | compact arm: `exp(::DiagonalTensorMap)` is unconditionally elementwise |
| `Tensor::exp` | MatrixAlgebraKit | 0.6.9 | `implementations/exponential.jl:73-91` | Hermitian arm per block: `MatrixFunctionViaEigh`, `exp(A) = Y Yᴴ` with `Y = V exp(D/2)` (MAK's real branch, `syrk`; symtn uses it for every scalar as a full product, then `copytri`), so a representable result is finite where `exp(D)` alone overflows; route selection stays TensorKit 0.17.0's |
| `Tensor::flip` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:8-29` | |
| `Tensor::flip` | TensorKit | 0.17.0 | `fusiontrees/braiding_manipulations.jl:384-413` | per-leg Z-isomorphism phase (χ, θ) of the fusion-tree `flip` |
| `Tensor::from_subblock_fn` | TensorKit | 0.17.0 | `tensors/tensor.jl` | divergence: no TK counterpart (name-only row — no single defensible range); TK's constructor surface is `undef`/`zeros`/`ones` (283-318) and the rand family (320-408) |
| `Tensor::inner` | TensorKit | 0.17.0 | `tensors/vectorinterface.jl:114-123` | `VectorInterface.inner`, quantum-dimension weighted; TK `dot` alias at `tensors/linalg.jl:255` |
| `Tensor::inv` | TensorKit | 0.17.0 | `tensors/linalg.jl:375-387` | |
| `Tensor::inv` | TensorKit | 0.17.0 | `tensors/diagonal.jl:357` | compact arm, every fusion mode: `inv(::DiagonalTensorMap)` is `inv.(d.data)` on the same bond |
| `Tensor::solve` | TensorKit | 0.17.0 | `tensors/diagonal.jl:358-361`, `tensors/linalg.jl:397-407` | compact divisor, every fusion mode: `D1 \ D2` stays diagonal; `D \ t` is blockwise `Diagonal \ Matrix` (bond-axis scaling) |
| `Tensor::isometry` | TensorKit | 0.17.0 | `tensors/linalg.jl:149-158` | |
| `Tensor::isomorphism` | TensorKit | 0.17.0 | `tensors/linalg.jl:102-109` | also TK `id(V)` (75-82) as `isomorphism(V, V)` and `unitary` (129-132), whose extra Euclidean check every symtn provider satisfies |
| `Tensor::left_null` | MatrixAlgebraKit | 0.6.9 | `interface/orthnull.jl:167-244` | |
| `Tensor::left_polar` | MatrixAlgebraKit | 0.6.9 | `interface/polar.jl:3-20` | TK factor-space glue on the TensorKit `left_polar` rows below |
| `Tensor::left_polar` | MatrixAlgebraKit | 0.6.9 | `implementations/polar.jl:59-70`, `:87-95` | per-block `PolarViaSVD`: `svd_compact!`, `W = U Vᴴ`, `sqrt(S)` scaling of `Vᴴ`, `P = _mul_herm!(√S Vᴴ)'` (`herk`/`syrk` for BLAS scalars; symtn a full product, projected Hermitian); symtn's SVD phase gauge is not applied, as it cancels in both factors |
| `Tensor::lq_compact` | MatrixAlgebraKit | 0.6.9 | `interface/lq.jl:22-43` | TK diagonal fast-path divergence on the TensorKit `lq_compact` row below |
| `Tensor::lq_full` | MatrixAlgebraKit | 0.6.9 | `interface/lq.jl:3-20` | |
| `Tensor::map_diagonal` | TensorKit | 0.17.0 | `tensors/diagonal.jl:384-390` | `DiagonalTensorMap($f.(d.data), d.domain)` with the caller's `f`; compact diagonals only |
| `Tensor::diagonal_pow` | TensorKit | 0.17.5 (`~/.julia/packages/TensorKit/rw92F`) | `tensors/diagonal.jl:362` (`inv`), `:376` (`pinv`'s elementwise rule; its `atol`/`rtol`/`tol` at `:373-375`), `:391-397` (the matrix-function loop whose `@eval` at `:396` defines `sqrt`); `ext/TensorKitChainRulesCoreExt/linalg.jl:184-203` (their `rrule`) | `x^p` of each stored diagonal value; a negative power of `\|x\| < rank_atol` is zero by `pinv(d; atol = rank_atol)`'s elementwise rule `abs(x) < tol ? zero(x) : pinv(x)`, whose `atol > 0` sets `rtol = 0` and so `tol = rank_atol`; derivatives are the scalar derivative on the projected diagonal, as the `rrule`; a general real `p` has no TensorKit entry; `Tracked` on a dense payload checked diagonal; Host on a compact diagonal with no cut, a negative power of an exact zero being IEEE as `inv(d)` for a real scalar type, while a complex zero gives `+∞ + 0i` where Julia's `inv(0.0 + 0.0im)` is `NaN + NaN·im`; QSpace has no diagonal-power entry (`Class/@QSpace/sqrt.m` is `p = 0.5` alone) |
| `Tensor::norm`, `Tensor::norm_with` | TensorKit | 0.17.0 | `tensors/linalg.jl:257-275` | `norm(t)` and `norm(t, p)` and the `_norm` block reduction: `p = 2` is the quantum-dimension-weighted Frobenius norm, `p == Inf` (`linalg.jl:262-265`) the unweighted maximum absolute stored entry |
| `Tensor::permute` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:242-259` | |
| `Tensor::pinv` | TensorKit | 0.17.0 | `tensors/linalg.jl:388-396` | |
| `symtn_network::contract!` | TensorOperations | 5.5.2 (`~/.julia/packages/TensorOperations/v3RvJ`) | `indexnotation/parser.jl:103-110` and `indexnotation/instantiators.jl:200-297` (`instantiate_contraction`) | `=`, `+=`, `-=`: only the last contraction of a product writes into the existing tensor, with `(α, β)` equal to `(1, 0)`, `(1, 1)`, `(-1, 1)` |
| `symtn_network::planar!` | TensorKit | 0.17.5 (`~/.julia/packages/TensorKit/rw92F`) | `planar/macros.jl:2` (`@planar`), `:102` (`@plansor`); `planar/analyzers.jl:5` (`get_possible_planar_indices`), `:77` (`possible_planar_complements`); `planar/preprocessors.jl:5` (`_conj_to_adjoint`), `:437` (`_check_planarity`) | the boundary of a tensor, the joining of two boundaries and the rotation of the left-hand side; the axis numbers of the contraction are fixed at expansion, as by `canonicalizeplanarindices` (`planar/postprocessors.jl:104`) |
| `symtn_network::planar!` | TensorOperations | 5.5.2 (`~/.julia/packages/TensorOperations/v3RvJ`) | `indexnotation/contractiontrees.jl:217` (`defaulttreebuilder`), `:61` (`insertcontractiontrees!`) | the order of a product: its branch for labels that are not integers, left to right, and a product in parentheses first; difference: no NCON order |
| `Tensor::qr_compact` | MatrixAlgebraKit | 0.6.9 | `interface/qr.jl:22-44` | TK diagonal fast-path divergence on the TensorKit `qr_compact` row below |
| `Tensor::qr_full` | MatrixAlgebraKit | 0.6.9 | `interface/qr.jl:3-20` | see also the TensorKit `qr_full` row below |
| `Tensor::repartition` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:464-474` | |
| `Tensor::right_null` | MatrixAlgebraKit | 0.6.9 | `interface/orthnull.jl:246-323` | |
| `Tensor::right_polar` | MatrixAlgebraKit | 0.6.9 | `interface/polar.jl:22-40` | TK factor-space glue on the TensorKit `right_polar` row below |
| `Tensor::right_polar` | MatrixAlgebraKit | 0.6.9 | `implementations/polar.jl:71-82`, `:87-95` | per-block `PolarViaSVD` mirrored: `Wᴴ = U Vᴴ`, `sqrt(S)` scaling of `U`, `P = _mul_herm!(U √S)` |
| `Tensor::scale` | TensorKit | 0.17.0 | `tensors/vectorinterface.jl:24-27` | `VectorInterface.scale`, behind `α * t` |
| `Tensor::space` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:196-201` | `space(t, i)` flat-leg convention (domain legs dualized) |
| `Tensor::svd_compact` | MatrixAlgebraKit | 0.6.9 | `interface/svd.jl:23-42` | |
| `Tensor::svd_full` | MatrixAlgebraKit | 0.6.9 | `interface/svd.jl:3-21` | |
| `Tensor::svd_vals` | MatrixAlgebraKit | 0.6.9 | `interface/svd.jl:144-156` | |
| `Tensor::tr` | TensorKit | 0.17.0 | `tensors/linalg.jl:319-327` | |
| `Tensor::trace_pairs` | TensorKit | 0.17.0 | `tensors/tensoroperations.jl:72-87` | `TO.tensortrace!` |
| `Tensor::transpose` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:401-411` | TK `transpose` with its cyclic `Index2Tuple` always explicit; TK's argument-free default is the full rotation |
| `Tensor::twist` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:62-97` | `twist!` (62-78) and `twist` (90-97) |
| `Tensor::zeros` | TensorKit | 0.17.0 | `tensors/tensor.jl:283-318` | the generated `zeros`/`ones` constructor pair |
| `sector` (module doc) | TensorKitSectors | 0.3.4 | `product.jl:245-294` | `ProductSector` / Deligne product `⊠` |
| `BlockFusionTrees` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:348-352` | named after `fusiontrees(t)`; its accessors mirror the `f₁.uncoupled`/`f₂.uncoupled`/coupled fields of TK fusion-tree pairs, and `blocksectors` (331-335) is the coarser surface it deliberately is not |
| `GradedSpace` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:2-29` | the struct this leg type mirrors (docstring 2-25, definition 26-29) |
| `GradedSpace::degeneracies` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:96-101` | `dim(V, c)` |
| `GradedSpace::is_dual` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:114` | `isdual(V) = V.dual` — the orientation flag TK's `V'` toggles |
| `GradedSpace::sectors` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:180-187` | divergence: symtn returns stored labels as-is, TK dualizes stored keys on read when `isdual(V)` |
| `GradedSpace::truncspace` | TensorKit | 0.17.0 | `factorizations/truncation.jl:261-270` | `findtruncated(_svd)` for `TruncationSpace` — the semantics of the strategy; `truncspace` itself is `factorizations/truncation.jl:23-26` |
| `GradedSpace::find_truncated` | MatrixAlgebraKit | 0.6.9 | `implementations/truncation.jl:6-15`, `implementations/svd.jl:231-236` | `svd_trunc!` is `svd_compact!` + `truncate` (`findtruncated` on `diagview(S)`, then indexing) + `truncation_error!`, and `eigh_trunc!`/`eig_trunc!` are the same on `(D, V)`; symtn exposes the steps (`diagview`, `find_truncated`, `restrict_leg`) and the entries `svd_trunc`, `eigh_trunc` and `eig_trunc` (rows below); `restrict_leg` on both legs of a compact `s`/`d` is TensorKit `truncate_diagonal!` (`factorizations/truncation.jl:59-66`), on one bond leg `truncate_domain!`/`truncate_codomain!` (41-58); on CUDA storage `restrict_leg` moves the kept positions on the device, as those broadcasts do for `CuArray` blocks (TensorKit 0.17.1, one move-kernel launch for all blocks where TensorKit broadcasts per coupled sector) |
| `Tensor::svd_trunc` | MatrixAlgebraKit, TensorKit | 0.6.12, 0.17.1 | MAK `implementations/svd.jl:264-268` (`svd_trunc!`), `implementations/truncation.jl:168-175` (`truncation_error!`), `ext/MatrixAlgebraKitChainRulesCoreExt.jl:194-214` (its rrule); TK `factorizations/truncation.jl:68-82` (`truncate(::typeof(svd_trunc!), …)`), 315-323 (`truncation_error!` over a `SectorVector`) | `svd_compact!`, `findtruncated_svd` on `diagview(S)`, the kept columns/rows of `U`, `S`, `Vᴴ`, and `ϵ = norm` of the zeroed-out kept values (dim-weighted per sector in TK); symtn returns exactly its composition `svd_compact` → `diagview` → `find_truncated` → `restrict_leg`; on CUDA storage the factors stay on the device and only the `K` diagonal entries of `s` are downloaded for a host decision, where TensorKit's GPU path (`ext/TensorKitGPUArraysExt.jl:79-97`, `findtruncated_svd` on a `GPUSectorVector`) decides on the device and moves the keep mask; with `ϵ` as `TruncatedSelection::error` (a detached `f64`; MAK's rrule refuses a cotangent of `ϵ`). An exception to the steps-only rule, which admits a compound entry when it carries information the composition cannot provide at reference cost: the kept set of the three factors as one decision, which a reverse rule built from tracked operations needs statically to multiply on the kept positions alone, as MAK's rrule closes over `ind` |
| `Tensor::eigh_trunc` | MatrixAlgebraKit, TensorKit, QSpace | 0.6.12, 0.17.1, dd2cc7e | MAK `implementations/eigh.jl:165-169` (`eigh_trunc!`), `implementations/truncation.jl:168-175` (`truncation_error!`); TK `factorizations/truncation.jl:133-150` (`truncate(::typeof(eigh_trunc!), …)`), 315-323 (`truncation_error!`); its rrule: MAK `ext/MatrixAlgebraKitChainRulesCoreExt.jl:90-141` (`_make_eigh_trunc_pullback`), `pullbacks/eigh.jl:1-44, 67-104` (`eigh_pullback!` with `ind`), TK `factorizations/pullbacks.jl:27-44`; QSpace `Source/eigQS.cc:EIGEN_SYM_QS`, `Source/QSpace.cc:EigenSymmetric`, `Source/gathered.cc:markSet` | `eigh_full!`, `findtruncated` on `diagview(D)` ranked `by = abs`, the kept columns of `V` and entries of `D`, and `ϵ = norm` of the discarded values, dim-weighted in TK; symtn returns exactly its composition `eigh_full` → `diagview` → `find_truncated` → `restrict_leg`. Kept states stay in stored order, as the Boolean mask of TK's `truncrank` keeps them; MAK's `truncrank` on one matrix returns the order of `sortperm`. QSpace ranks the signed value (the lowest eigenvalues, or the largest with `Rtrunc`), counts multiplets and returns the discarded factors in place of an error. A gradient runs MAK's rrule on the kept positions `ind`; symtn applies `Q + Q†`, `Q = V M V_W†`, three products of `n² p`, where `eigh_pullback!` applies its two blocks one after the other. QSpace has no derivative rule |
| `Tensor::eig_trunc` | MatrixAlgebraKit, TensorKit | 0.6.12, 0.17.1 | MAK `implementations/eig.jl:148-152` (`eig_trunc!`); TK `factorizations/truncation.jl:133-150` (`truncate(::typeof(eig_trunc!), …)`), 315-323 (`truncation_error!`) | the row above on `eig_full!`, `by = abs` on the complex values; `ϵ` is the norm of the discarded eigenvalues, not a residual, for a non-normal tensor. QSpace has no counterpart: its `zgeev` wrapper (`Source/wbarray_blas.cc`) is not applied to a `QSpace` |
| `GradedSpace::extend_spectrum` | TensorKit | cfaa073 | `src/factorizations/truncation.jl` `MAK.truncate(::typeof(left_null!), (U, S), strategy)` | `extended_S`: `diagview(S)` copied into a zero `SectorVector` over `fuse(codomain(U))`; symtn exposes the padding as a step so `find_truncated` keeps its complete-spectrum check |
| `Truncation::below`, `Truncation::rank_smallest` | MatrixAlgebraKit | 0.6.8 | `interface/truncation.jl` `null_truncation_strategy`, `trunctol(; keep_below = true)`, `truncrank(; rev = false)`; `implementations/truncation.jl` `findtruncated(::TruncationByValue)` | the rank-revealing null space `left_null(t; alg = :svd, trunc)` is `svd_full` + `extend_spectrum` + `find_truncated` + `restrict_leg` |
| `Truncation::rank_max_weight` | TensorKit | 0.17.0 | `factorizations/truncation.jl:171-203` | symtn extension with no upstream path: TensorKit has only the greedy `truncrank` (`findtruncated(::SectorVector, ::TruncationByOrder)`), which `Truncation::rank` follows; this policy solves the same weighted budget as a knapsack, exactly for `rtol = 0` and to a `1 - rtol` factor otherwise |
| `GradedSpace::dual` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:112` | divergence: TK flips the flag and dualizes lazily on read; symtn rewrites the stored sector table eagerly |
| `GradedSpace::dual` | TensorKit | 0.17.0 | `spaces/vectorspaces.jl:69-73` | the `dual(dual(V)) == V` contract |
| `GradedSpace::new` | TensorKit | 0.17.0 | `spaces/gradedspace.jl:70-85` | `GradedSpace` / `Vect[I]` constructor family |
| `Tensor` | TensorKit | 0.17.0 | `tensors/tensor.jl:10-35` | convention: payload scalar `T` independent of the sector type, as TK's `TensorMap{T, S, ...}` parameters separate them |
| `Tensor::absorb` | TensorKit | 0.17.0 | `tensors/linalg.jl:531-545` | `absorb` (531), `absorb!` (532-545); rank-check `DimensionError` at 533-534; shared-block `min` region copy at 538-543 |
| `Tensor::adjoint` | TensorKit | 0.17.0 | `tensors/adjoint.jl:9-19` | dense storage returns a lazy parent-backed view; compact diagonal storage keeps its direct owned conjugation path |
| `Tensor::block` | TensorKit | 0.17.0 | `tensors/tensor.jl:447,462-476`, `tensors/adjoint.jl:28`, `tensors/diagonal.jl:153-168` | zero-copy view of the coupled-sector matrix; lazy adjoint `block(parent, c)'`, compact diagonal `Diagonal(view)`. an absent sector is the empty `blockdim(codomain, c) × blockdim(domain, c)` view. Divergence: rows/columns follow symtn's storage tree order, reported by `CoupledBlock::row_trees`/`col_trees` |
| `Tensor::blocks` | TensorKit | 0.17.0 | `tensors/tensor.jl:449,455-460`, `tensors/abstracttensor.jl:380-385` | `c => block(t, c)` pairs, in storage sector order |
| `Tensor::subblock_count` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:346-352` | `length(fusiontrees(t))`, the subblock count, not `blocksectors` |
| `Tensor::subblocks` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:415`, `tensors/tensor.jl:480-491` | `subblocks(t)` / `subblock(t, (f₁, f₂))` |
| `Tensor::cat` | TensorKit | 0.17.0 | `tensors/linalg.jl:498-514` | `catcodomain` (`Side::Codomain`): domain match 499-500; codomain duality 503-504; direct sum `V = V1 ⊕ V2` 506; per-sector row slabs, `t1` first, 509-512 |
| `Tensor::cat` | TensorKit | 0.17.0 | `tensors/linalg.jl:479-497` | `catdomain` (`Side::Domain`): codomain match 480-483; domain duality 486-487; direct sum `V = V1 ⊕ V2` 489; per-sector column slabs, `t1` first, 492-495 |
| `Tensor::codomain_rank` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:239-241` | `numout` |
| `Tensor::codomain` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:204-214` | `codomain(t)` |
| `Tensor::contract` | TensorKit | 0.17.0 | `tensors/tensoroperations.jl:159-167` | destination structure `permute(compose(sA, sB), pAB)` |
| `Tensor::domain_rank` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:253-255` | `numin` |
| `Tensor::domain` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:217-226` | `domain(t)` |
| `Tensor::exp` | TensorKit | 0.17.0 | `tensors/linalg.jl:44` | `exp` copies, then calls `exp!` |
| `Tensor::exp` | TensorKit | 0.17.0 | `tensors/linalg.jl:420-427` | `exp!`: `domain == codomain` check, per-block dense exponential |
| `Tensor::flip` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:21-29` | |
| `Tensor::flip` | TensorKit | 0.17.0 | `fusiontrees/braiding_manipulations.jl:384-413` | per-leg Z-isomorphism phase (χ, θ) of the fusion-tree `flip` |
| `Tensor::imag` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:718-728` | `Base.imag` |
| `Tensor::insert_unit` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:124-138` | `insertleftunit(t, numout(t) + position + 1)` for `Side::Domain` |
| `Tensor::insert_unit` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:129-130` | `TensorMap` arm: payload reused, space rewrapped |
| `Tensor::insert_unit` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:132-137` | non-`TensorMap` arm: `similar` + blockwise copy |
| `Tensor::insert_unit` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:158-172` | `insertrightunit(t, position)` for `Side::Codomain` |
| `Tensor::isometry` | TensorKit | 0.17.0 | `tensors/linalg.jl:149-158` | |
| `Tensor::isomorphism` | TensorKit | 0.17.0 | `tensors/linalg.jl:102-109` | also TK `id(V)` (75-82) as `isomorphism(V, V)` and `unitary` (129-132), whose extra Euclidean check every symtn provider satisfies |
| `Tensor::left_polar` | TensorKit | 0.17.0 | `factorizations/matrixalgebrakit.jl:204-208` | factor spaces: `w` on the input's homspace, `p` on `domain ← domain` |
| `Tensor::left_polar` | TensorKit | 0.17.0 | `factorizations/diagonal.jl:8-14` | `DiagonalTensorMap` gets only `copy_input` for the polars — no diagonal polar specialization |
| `Tensor::leg_dims` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:196-201` | `space(t, i)` |
| `Tensor::lq_compact` | TensorKit | 0.17.0 | `factorizations/diagonal.jl:29-41,61-66` | divergence: TK's `DiagonalAlgorithm` LQ fast path not adopted |
| `Tensor::materialize` | TensorKit | 0.17.1 | `tensors/linalg.jl:3,196-201`, `tensors/adjoint.jl:28` | `copy(adjoint(t)) = copy!(similar(t), t)`: one allocation, one conjugate transpose per coupled block |
| `Tensor::materialize` | TensorKit | 0.17.1 | `tensors/tensor.jl:431` | `copy(::TensorMap)`: fresh storage for an owned dense input |
| `Tensor::materialize` | TensorKit | 0.17.1 | `tensors/diagonal.jl:111-121` | divergence: `copy(::DiagonalTensorMap)` stays diagonal; `materialize` densifies, as `TensorMap(d)` does |
| `Tensor::norm`, `Tensor::norm_with` | TensorKit | 0.17.0 | `tensors/linalg.jl:257-275` | `norm(t)` and `norm(t, p)` and the `_norm` block reduction |
| `Tensor::qr_compact` | TensorKit | 0.17.0 | `factorizations/diagonal.jl:16-28,61-66` | divergence: TK's `DiagonalAlgorithm` QR fast path not adopted |
| `Tensor::qr_full` | TensorKit | 0.17.0 | `factorizations/diagonal.jl:16-28,61-66` | same non-adoption as `qr_compact` |
| `Tensor::rand_with_seed` | TensorKit | 0.17.0 | `tensors/tensor.jl:320-408` | the generated `rand` family; divergence: TK threads a caller-supplied `rng` (overloads at 363-406 inside the generated block), the explicit seed is its counterpart; no seedless form |
| `Tensor::rank` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:267` | `numind` |
| `Tensor::real` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:707-717` | `Base.real` |
| `Tensor::remove_unit` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:186-197` | |
| `Tensor::right_polar` | TensorKit | 0.17.0 | `factorizations/matrixalgebrakit.jl:210-214` | factor spaces: `p` on `codomain ← codomain`, `wh` on the input's homspace |
| `Tensor::scalar` | TensorKit | 0.17.0 | `tensors/tensoroperations.jl:446-451` | empty payload reads as zero |
| `Tensor::convert` | TensorKit | 0.17.0 | `tensors/abstracttensor.jl:696-705` | `Base.complex` and `convert(TensorMap{T}, t)`; sealed pair list, no complex -> real |
| `Tensor::to_array` | TensorKit | 0.17.1 | `tensors/abstracttensor.jl:730-750` | physical expansion; leg order from `spaces/gradedspace.jl` `axes(V, c)`/`sectors(V)` (a dual `V'` in `V`'s order); tests `symtn/tests/physical_dense.rs`: in-test U(1) and Racah CG expansions, plus sampled dual-leg entries whose provenance is in "Physical-dense executable oracle" above |
| `Tensor::from_array` | TensorKit | 0.17.1 | `tensors/tensor.jl:210-248` (constructor, `project_symmetric_and_check`), `tensors/abstracttensor.jl:752-797` (`project_symmetric!`) | adjoint projection and coupled-sector normalization, then the check that the projection expands back to the array within the absolute Frobenius bound `sqrt(eps)`; no check for `Trivial` (238-241), here wherever there are as many independent reduced elements as physical entries; divergence: symtn refuses an infinite entry that the projection reproduces, which `isapprox` accepts by its elementwise fallback; executable fixture provenance is recorded above |
| `Tensor::twist` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:90-97` | `twist`; in-place `twist!` at 62-78 |
| `Tensor::twist` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:34-51` | `has_shared_twist` identity-twist detection |
| `Tensor::twist` | TensorKit | 0.17.0 | `tensors/indexmanipulations.jl:91-93` | `copy = false` default shares `t` on identity twist |
| `Tensor::twist` | TensorKit | 0.17.0 | `tensors/diagonal.jl:84-89` | `similar(::DiagonalTensorMap)` preserves diagonal storage, so TK's diagonal twist stays diagonal |
| `Tensor::zeros_like` | TensorKit | 0.17.0 | `tensors/vectorinterface.jl:7-20` | `zerovector` |
