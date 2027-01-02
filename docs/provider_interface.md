# Symmetry providers

A provider supplies categorical data for `GradedSpace<R>` and
`Tensor<R, D, S>`. Built-in and application categories use the same
operation bounds. Facade imports are under `symtn::sector`.

This page defines the adapter, identity, codec and capability contracts. See
[design](design.md) for tensors and
[TensorKit's manual](https://docs.juliahub.com/General/TensorKit/stable/) for theory.

## Adding a symmetry

A symmetry is a `fusion_symbols::category::FusionCategory`: fusion-symbols owns
its mathematics (fusion, N, F, R, A, B, dimensions, twists, gauge
certificates). `CategoryRule<C, K>` turns a category `C` into a symtn provider
under a codec `K: CategoryCodec<C>`, which owns what symtn needs beyond the
mathematics: public labels, the `SectorId` numbering, `RuleIdentity`, sector
order, operation-specific representability, error translation, and the
admission mode. A codec contains no symbol formula.

For an enumerable category, use `EnumeratedCodec`:

```rust
use fusion_symbols::finite;
use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeFusion};

let z3 = CategoryRule::try_new(
    finite::ZN::new(3)?,
    EnumeratedCodec::<MultiplicityFreeFusion>::new(),
)?;
```

Labels are category objects; IDs and sector order follow enumeration, and
fusion channels retain category order. Equal category values share a rule
identity, also after every rule over one of them is dropped: the identity owns
the byte sequence the category's `Hash` writes (charged to caches by its
length), never the category. That sequence must determine the category, as
fusion-symbols' `FusionCategory` contract requires ("category equality and
hashing use full mathematical identity").
`FusionAlgebraError` distinguishes invalid IDs, unrepresentable labels or
fusion outcomes, and category failures with their source errors.

Implement `CategoryCodec` only for labels, numbering, or validation order of
your own. Its `admit` hook admits an operation's inputs (`CategoryOperation`)
and may check representability in any order; `admit_r` may admit an R block
known to be zero without converting every input; `rule_identity` returns a
complete canonical identity or `None` for a fresh identity per constructed
rule (shared by its clones).

The codec's type parameters select the admission:

| codec selector | provider traits of the rule |
| --- | --- |
| `Mode = MultiplicityFreeFusion`, `Error = FusionAlgebraError` | `FusionRule`, `CheckedFusionAlgebra`, `SectorCodec`, `MultiplicityFreeFusionRule`, `MultiplicityFreeFusionSymbols`, `MultiplicityFreeRigidSymbols` |
| `Mode = GenericFusion` | `CheckedGenericFusion` (always reporting `Generic` fusion), `CheckedGenericRigidSymbols`, `CheckedGenericPivotal` |
| `Unit = CanonicalUnitAdmission` | additionally `CanonicalUnitFusionRule` or `CheckedCanonicalUnitFusionRule` |

`EnumeratedCodec<M, U = CanonicalUnitAdmission>` takes the mode and the unit
selector as `M` and `U`. Every rule implements `TypedSectorAdmission` with its
codec's labels, error, and mode. `CategoryRule::try_new` refuses
multiplicity-free admission of a category whose fusion has multiplicity, a
fusion or braiding style symtn does not know (`IncompatibleFusionStyle`,
`UnsupportedBraidingStyle`), canonical-unit admission of a category without the `has_canonical_unit`
certificate (`UncertifiedUnitAdmission` admits it without the markers), and a
unit the codec cannot encode or round-trip; an invalid mode, error, or marker
combination does not compile.

The provider traits are sealed: they are the bounds generic code names, not
an extension point. Z_N and the AnyonWiki tables are `CategoryRule`s
(`ZN` names the multiplicity-free `EnumeratedCodec` instantiation;
a table is `CategoryRule<TableCategory, EnumeratedCodec<_>>`, which
`Anyon` names in the multiplicity-free mode). Fermion parity
and CU(1) carry no data, so `FermionParity` and `CU1` are
unit structs that implement the traits through the same category adapter and
the same codec. U(1) and `Lie` do so with private codecs that
keep their labels, ids, identities and checked errors; so does the unit
struct `Trivial`, fusion-symbols' `ZN::new(1)` (Rep(Z_1),
TensorKit's `Trivial`) labelled by symtn's `TrivialIrrep`.
`Product` uses the same adapter over
fusion-symbols' `Product`. Native implementations remain under `testing` for
fixtures that implement
`symtn_sectors::testing::Provider` (re-exported as
`symtn_core::testing::Provider`) to inject failures or instrument queries.

## The provider traits

`TypedSectorAdmission::Mode` selects one of two paths:

| Mode | Capabilities |
| --- | --- |
| `MultiplicityFreeFusion` | Infallible `FusionRule`, fallible `CheckedFusionAlgebra`, `SectorCodec` and multiplicity-free symbol/rigidity traits; label and error types must agree |
| `GenericFusion` | Checked fusion, rigidity, pivotal and symbol traits required by the operation; CUDA for transforms, twist, contraction, trace, elementwise, inner/norm, materialize and the compact factorizations |

Each operation adds its coefficient and payload bounds. Outer multiplicity
(`N_ab^c > 1`) requires the checked Generic path.

Z_N, fermion parity and CU(1) use the
[enumerated codec](../symtn-sectors/src/enumerated.rs): their labels are
fusion-symbols' `ZNIrrep`, `FermionParityIrrep` and `CU1Irrep`, and an id is
the object's enumeration index. A Z_N identity is the category value; the
data-less rules have one identity each. Labels
come from fusion-symbols' constructors: `ZNIrrep::new(charge, modulus)` (the
modulus is `rule.category().modulus()`), `FermionParityIrrep::{EVEN, ODD}` and
`CU1Irrep::new(j, s)` (`s = 0` for `0+`, `1` for `0-`, `2` for a charge
`j > 0`, written `spin(1) / 2`, `spin(1)`, ... with `symtn::sector::spin`). Checked queries validate
ids in argument order (for `N`: left, right, then coupled). A CU(1) fusion
channel past fusion-symbols' `u32` twice charge is `FusionNotRepresentable`;
`N` is the exact category value there, as in TensorKit. `U1` keeps
its own type over the shared adapter, with fusion-symbols' `U1Irrep` as the
label (`U1Irrep::new(charge)`, `SectorId::from(label)`); a U(1) sum outside
`i32` is `FusionNotRepresentable` for fusion and, stricter than TensorKit's
`0`, for `N`. `Trivial` is the rule of tensors without
symmetry: one sector, `TrivialIrrep`, id `0`, every symbol `1`, so a tensor
is one dense block and its spaces are TensorKit's `ℂ^n`
(`GradedSpace::new(Trivial, n)`; no other rule accepts a dimension
without labels). Space and tensor entries
that take a label (`GradedSpace::new`, `degeneracy`, `LegSelection::new`,
`positions`, `Tensor::block`, `Tensor::diagonal`) accept any
`IntoSector` value and convert it through the rule, as TensorKit's
`GradedSpace{I}` runs `convert(I, c)`: `charge(q)` for U(1) (`q` in the
`i32` range) and for Z_N (reduced by the rule's modulus), `(spin(1) / 2, s)` for CU(1), a
spin such as `spin(0)`, `spin(1) / 2` or `spin(3) / 2`, Dynkin labels or `(dynkin, charges)` for a Lie group, `object(index)` for an
`Anyon`, a pair for a product,
or the rule's own label. A value the fusion-symbols constructor rejects is
the rule's label error, naming the value. A bare integer is not a label:
in a `(label, degeneracy)` pair it would be indistinguishable from the
degeneracy, so `[(0, 2)]` does not compile; write `[(charge(0), 2)]`. The
other built-in rules
keep their own types over the shared
adapter. `CategoryRule` admits every pinned AnyonWiki `TableCategory`,
including Fibonacci, Ising and fusion-only Rep(S₃), with labels
fusion-symbols' `TableObject` and identity the category value (its
AnyonWiki uuid). `Anyon::fibonacci()` and `Anyon::ising()` build the two
common ones, and `object(index)` writes their labels by position in the table:
Fibonacci is `1, τ`, Ising `1, ψ, σ`. An index past the last object is
`FusionAlgebraError::InvalidSector`.
The [U(1)](../symtn-sectors/src/abelian.rs) rule forwards every symbol,
including A/B; its physical entries also use the category's CGC.
The [Lie-group](../symtn-sectors/src/lie.rs) rule uses `LieGroup` through the adapter.
symtn validates IDs before constructing category objects and queries the
category's `frobenius_schur_phase`.

| Lie wrapper | symtn codec and admission | mathematical authority |
| --- | --- | --- |
| `Lie<M>` | graded-lexicographic ids over Dynkin labels then zigzag torus charges, TensorKit `ProductSector` order keys per factor, channels sorted by encoded id, fusion-symbols' `LieIrrep` as the typed label, labels as representable as fusion-symbols makes them; `M` = checked `Generic` at every rank or multiplicity-free for a `Unique`/`Simple` group; in multiplicity-free mode, physical indices are the Kronecker product of the rank-one factors' descending-`m` carriers in Dynkin-label order (first factor most significant, as TensorKit's `ProductSector` `fusiontensor`), tori one-dimensional, and a doubled spin beyond `i32` or a carrier dimension beyond `u32::MAX` is `PhysicalBasisError::Unsupported` | every `GroupId` that `LieGroup::new` executes (every simple type A–G, semisimple products, tori, U(n) and central quotients), with full character-lattice admission; exact A1/B1/C1 symbols; each physical entry is read from fusion-symbols' CGC block of the group (`GroupRepresentations::cgc`; a composite group's entries are the exact products of its factors' entries, rounded once), after validating admission, multiplicity and carrier indices |

The rule keeps its identity, sector order, typed errors and validation order.
`Lie` keeps shaped empty F/R blocks for absent channels and rejects
nonfinite dimensions. It constructs the category eagerly, so unsupported
groups fail at construction. A group with one coordinate (a rank-one simple
factor or a rank-one torus) has no interner: fusion-symbols stores its irrep
inline, so the codec converts between the id (`2j`, or the zigzag charge) and
the irrep arithmetically, with one fusion-symbols admission check per
conversion and no hash, lock or allocation. Every other group reuses its
bounded irrep interner: a warm hit clones the provider's allocation-free
handle, without a Dynkin-label `Vec`. The adapter has no separate object
cache. Encoding interns the irrep on a miss, so fusion-symbols checks
representability once per interned sector; while the sector is interned, a
warm encode is arithmetic and one lookup, without allocation; admission runs
in fusion-symbols on a miss. The interner holds at most `IRREP_TABLE_CAPACITY` (65,536)
sectors; past it, each encode or decode miss builds a fusion-symbols irrep
again. Provider generation and returned symbol/channel
storage have their own allocation costs; Generic blocks copy provider data.
Labels that fusion-symbols cannot represent (for example a rank-one doubled
spin above `u32::MAX` or a torus charge beyond `±i32::MAX`), and labels whose id
overflows `usize`, return `LieRuleError::UnrepresentableLabel`, both
on encoding and when a fusion produces them; a fusion overflow names the
coordinate-wise sum of its inputs, the product's highest weight.

`Lie::su2()` (multiplicity-free) and `Lie::su(n)?` (checked Generic, `n >= 3`)
build SU(N); `Lie::su(2)` is `LieRuleError::Su2IsMultiplicityFree`.
For any group, construct the rule with `Lie::generic(group)` (mode
`GenericFusion`) or `Lie::multiplicity_free(group)`
(mode `MultiplicityFreeFusion`), where `group` is a fusion-symbols
`GroupId` (re-exported by `symtn_sectors`, `symtn_core` and `symtn::sector`);
`group_id()` borrows that complete metadata
and `category()` the `LieGroup`. Checked Generic mode reports `Generic`
fusion and `LieRuleError`. Multiplicity-free mode admits a group
whose fusion-symbols `fusion_style()` is `Unique` or `Simple` (tori, SU(2),
SO(3), Sp(2), D2, U(2) and their products), reports that style, answers the
multiplicity-free traits with `FusionAlgebraError` (an id outside the domain
is `InvalidSector`, a label without an id `UnrepresentableSectorLabel`, an
unrepresentable fusion outcome `FusionNotRepresentable`), and refuses any other
group with `LieRuleError::IncompatibleFusionStyle`. Over SU(2),
labels extend to `u32::MAX`.
Supported families are SU(n), Sp(m), Spin(n), SO(n), their adjoint forms and
fs's supported central quotients, including half-spin forms, and the
exceptional groups G2, F4, E6, E7 and E8, so every simple type, A–G, is
executed. Sp's argument is the even matrix dimension. D2 forms (Spin(4), SO(4),
PSO(4)), semisimple products, tori, U(n) and semisimple×torus quotients are
admitted wherever fusion-symbols executes them; a group it rejects returns its
`LieError` as `LieRuleError::Provider` at construction.
Every build provides the rule. Without `cgc-gen`, fusion-symbols executes
only groups whose simple factors are A1, B1, C1 or D2 (SU(2), SO(3), Sp(2),
Spin(4), U(2), tori and their products and quotients); any other group returns
`LieRuleError::MissingFeature { feature: "cgc-gen" }`. `cgc-gen`
enables fusion-symbols' `lie-generated` for the rest. It is a default feature of
`symtn` and `symtn-network`; `default-features = false, features = ["cpu-faer"]`
turns it off.

The typed label is fusion-symbols' `LieIrrep`, built with
`rule.category().irrep(..)`, `irrep_with_charges(..)` or `irrep_spin(..)`.
`TypedSectorAdmission::try_encode_label` and `try_decode_label` convert
between that label and its rule-local id; a label of another group is
rejected. Multiplicity-free rules also expose this conversion through
`SectorCodec`. `encode_irrep_with_charges(dynkin, charges)` retains the
coordinate-level entry for all groups.
The codec maps each charge by zigzag (`0, 1, -1, 2, -2, …`
to `0, 1, 2, 3, 4, …`) and ranks the whole coordinate vector by total grade
then lexicographically, so a single simple factor keeps its Dynkin-only ids.
`sector_order_key` does not use that rank: it lists one TensorKit position per
`GroupId` factor (a simple factor's own Dynkin rank, two SU(2) labels for D2,
and each charge's `U1Irrep` `findindex - 1`), so the rule orders sectors as
TensorKit orders the matching `ProductSector` and as a `Product` of
the same factors does. A warm key reads the interned irrep and allocates
nothing up to four positions, the key's inline capacity.
A cover such as `GroupId::cover(&[A(1), A(2)], 0)` gives bitwise-identical
channels, N, dimensions, duals, FS phases and F/R blocks (including the
multiplicity axis order) to the `Product` of its factor rules, with
`U1` for each torus factor, but the two rules have distinct identities.
Global-form restrictions, including torus congruences such as U(n)'s, leave
holes in that numbering: encoding or decoding an excluded label returns
`LieRuleError::Provider(LieError::NotAdmissible)`, unless the
label's id already overflows, which returns
`LieRuleError::UnrepresentableLabel`. Object conversion
checks the complete category membership before using an interned label.
The identity is the `GroupId` value under the rule type, mode included: codec, admission and
scalar conventions are fixed by the type, and the category data by the group
and the build. Construction records the sparse canonical `GroupId`'s hash
input once and comparison compares it in full, without building the character
lattice.
Equal lattices share one identity whatever constructor or basis built them;
full `GroupId` equality distinguishes isomorphic A1/B1/C1 groups. As for
`CategoryRule`, an identity outlives its rules: an artifact built with a
dropped rule binds to a later rule over an equal group. Persist semantic labels and rebuild caches when provider identity or
codec conventions change.

symtn retains only the bounded codec interner of a group with more than one
coordinate (65,536 label/object pairs and its dual lookup), with uncached
conversion after capacity is reached. It
computes no symbols and stores no symbol cache. fusion-symbols owns generated
coefficients in process-wide tiers, one retained-charge limit per data kind
(`fusion_symbols::cache`); irrep modules, completed channels and computed
phases share the CGC tier, 256 MiB by default. `LieGroup::new` builds no
coefficient data and does not reject a group by rank: generation is deferred
to the first query that needs it. The tier limits bound retained cache
entries, not temporary generation memory. The categorical scalar is
`f64`, and tensor execution uses the ordinary supported real/complex Host
payloads and, in either mode, the
[device operations listed below](#outer-multiplicity). Physical expansion is
provided only in multiplicity-free mode.
Sp fundamental representations have FS indicator -1 and twist +1; this is
bosonic braiding, not fermionic parity.

## 1. `FusionRule`

[`FusionRule`](../symtn-sectors/src/algebra.rs) supplies identity, styles,
vacuum, duals and ordered fusion channels. IDs are provider-local, not
physical labels: the engine uses `RuleIdentity` to prevent incompatible rules
from mixing. Infallible queries may panic outside their domain; checked
construction must establish representability first.

**Styles are claims the engine acts on.** `Unique` means every product has
exactly one channel; `Simple` means several channels but no multiplicity;
`Generic` admits multiplicity and may also be selected conservatively, as
a checked Generic `Lie` over `GroupId::su(2)` does. Declaring `Unique` when a product has two channels
selects a lowering that silently drops terms. `Bosonic`/`Fermionic` assert
symmetric braiding; `Anyonic` and
`NoBraiding` do not, so ordinary `contract` (and network contraction) rejects
them, as TensorKit `blas_contract!` does. Both modes admit `Bosonic` and
`Fermionic` ordinary contraction; `compose`, `planar_contract` and their
`_into` forms admit every style. Checked contraction, composition and planar
contraction require
`CheckedGenericPivotal<Scalar = f64>`; ordinary Fermionic contraction queries
its `try_twist_scalar` for the supertrace twist. Planar contraction uses
braid-free transposes and composition with no twist or R-symbol queries.
`UnsupportedContractionBraiding` carries the operation and style for
non-symmetric ordinary contraction or trace, whatever the storage form.

Checked contraction supports Host and CUDA storage and real f64 categorical
coefficients, with `TensorScalar` payloads (f32, f64, Complex32 or Complex64).
`planar_contract` is Host-only: CUDA storage returns `UnsupportedOnDevice`,
and on the device its crossing-free `transpose`s and `compose` run instead. Complex-coefficient providers
(table `CategoryRule`s and products containing one) remain outside this contraction
lane. On this lane production Fermionic providers include SU(3) × fZ2 with
outer multiplicity; Anyonic and NoBraiding planar admission is covered only
by test-local providers (synthetic toys, and Fibonacci's real F without its
braiding). A provider twist failure is
`CheckedGenericPlanError::Provider`, before replay or publication.

`fusion_channels` order is part of the convention. Keep it stable; table
rules use table object order.

### `RuleIdentity`

`RuleIdentity` is defined in
[`rule_identity.rs`](../symtn-sectors/src/rule_identity.rs). Equal
identities promise that all categorical data that can affect layout or
coefficients agrees: styles, vacuum, channels, duals, F, R, dimensions, twists,
bends, and the codec. It is not, by itself, the complete key for every retained
network plan.

For a custom codec identity, choose by how the rule carries data:

| Constructor | Use |
| --- | --- |
| `RuleIdentity::of_type::<Self>()` | Unit provider with no answer-changing data |
| `RuleIdentity::from_canonical_bytes::<Self>(prehash, bytes)` | Canonical encoding of every answer-changing parameter, or a key that selects one table within a build |
| `RuleIdentity::new_unique::<Self>()` | Fresh identity when canonicalization is unavailable; correct but prevents reuse across equal instances |

A bare `TypeId` misses parameters; an address distinguishes equal allocations
and can be reused after a drop. Neither is a sufficient identity.

## 2. `CheckedFusionAlgebra`

`CheckedFusionAlgebra` supplies fallible dual, fusion-channel and N-symbol
queries over `SectorId`. Checked construction uses these domain checks.
Both algebra interfaces must agree; `CategoryRule` forwards both to the same
admitted query. Provider failure returns no tensor or partial factor tuple,
but successful catalog entries from earlier queries may remain.

## 3. `SectorCodec`

`SectorCodec` maps public labels to `SectorId` and back. Typed spaces and
tensors expose those labels; raw IDs remain an expert interface. For example,
a table rule's `TableObject` is checked to belong to its table.

Four laws:

1. `decode(encode(x)) == x` for every representable label;
2. `encode(decode(id)) == id` for every decodable id;
3. distinct labels never encode to the same id;
4. **decode is total over the reachable algebra**: `vacuum`, and every id your
   own `dual` and `fusion_channels` produce from decodable inputs, must decode.

A decode domain narrower than this closure is a codec defect: it rejects
IDs produced by the provider's own valid algebra. Encoding may reject user
labels outside the representable range.

## Multiplicity-free coefficients

`MultiplicityFreeFusionRule` in `symtn-sectors/src/algebra.rs` is an empty
marker asserting
`N_ab^c ∈ {0, 1}`.

`MultiplicityFreeFusionSymbols` declares the coefficient
scalar and the two symbols:

```rust
type Scalar: CategoricalScalar + Send + Sync;
fn f_symbol_scalar(&self, a: SectorId, b: SectorId, c: SectorId,
                   d: SectorId, e: SectorId, f: SectorId) -> Self::Scalar;
fn r_symbol_scalar(&self, a: SectorId, b: SectorId, c: SectorId) -> Self::Scalar;
```

`CategoricalScalar` is also the checked Generic coefficient bound. It
includes division for quantum-dimension factors in traces.

Argument order is TensorKitSectors' `Fsymbol(a,b,c,d,e,f)` / `Rsymbol(a,b,c)`
verbatim: `e` is the `(a,b)` channel, `f` is the `(b,c)` channel, `d` is the
total.

F and R are defined only on admissible fusion configurations. Callers must
gate with N symbols: off-shell behavior may be zero, another scalar or a
panic. The same precondition applies to A/B symbols. Products inherit their
components' preconditions.

`MultiplicityFreeRigidSymbols` adds `dim_scalar`, `inv_dim_scalar`,
`sqrt_dim_scalar`, `inv_sqrt_dim_scalar`, `twist_scalar`, and
`frobenius_schur_phase_scalar`. Adapter-backed rules forward `a_symbol_scalar`
and `b_symbol_scalar` to the category's A and B. F-derived A/B defaults, both
scalar and Generic, exist only for fixtures in unit tests or under `testing`.

`has_trivial_associator_gauge()` selects direct permutation only when every
allowed F coefficient is exactly the scalar unit. It defaults to false;
`CategoryRule` and products forward the category certificate and braiding
style. Symmetric braiding
alone does not prove a trivial associator.

`CanonicalUnitFusionRule` asserts the vacuum is self-dual,
that `1 ⊗ a -> a` and `a ⊗ 1 -> a` are the only channels involved, and that
unitors and associators act as the identity there. Table `CategoryRule`s show `Simple`
providers that still qualify.

## Outer multiplicity

If `N_ab^c` can exceed 1, the provider implements `CheckedGenericFusion`,
`CheckedGenericRigidSymbols`, the checked pivotal/symbol capabilities needed by
the operations, and `TypedSectorAdmission` with
`Mode = GenericFusion`; a `CategoryRule` does so when its codec
selects that mode. These traits are deliberately independent of `FusionRule`
so that a provider with a finite generated catalog can use the checked path
while reporting unavailable data as an error. F, R, A, and B become dense
blocks (`GenericFArray`, `GenericRMatrix`) indexed by one-based vertex labels.
The sectors adapter validates returned F/R/A/B storage against logical axes
from checked N symbols on both admission paths. Wrong lengths produce
`CategoryAdapterError::MalformedSymbolData`; equal-volume wrong axes produce
`CategoryAdapterError::MalformedSymbolAxes { expected, actual }`. The codec
maps these to the provider's error type; `Lie` exposes the corresponding
`LieRuleError` variants. An absent vertex may use empty storage or a
single zero, which becomes scalar zero or an empty Generic block. Empty
storage for a live vertex and nonzero storage for an absent vertex are errors.
Successful multiplicity-free validation borrows the block without allocating.

`Lie` preserves its absent-channel admission before requiring a
finite dimension or an encoded derived dual. The tensor engine consumes the
category authority's A/B blocks through `try_a_symbol_generic` and
`try_b_symbol_generic`; it retains the dimension and Frobenius–Schur factors
of tree bends and folds. Production A/B accessors delegate directly to the
provider, whose admission owns error precedence and whose errors propagate
without core N, dual, F or rigidity queries. `Lie` reuses its interned dual for
the column N; all-Lie-group product admission retains the factors' derived dual
objects for that query. A custom `CategoryCodec::admit` override still runs unchanged;
its returned inputs require a separate dual calculation. Adapters own
production symbol validation. Only in unit tests or under `testing`, core
queries the row N, dual, and column N before the provider and repeats the
categorical shape check, so failures in that prefix take precedence for
native synthetic providers that can bypass adapters. Public tree and index
guards always apply.
`CheckedGenericRigidSymbols::try_dim_scalar` defaults to
`try_sqrt_dim_scalar²`; override it when `dim` is known exactly (`Lie` does),
because truncation budgets and quantum-dimension-weighted norms compare
`dim(c)` exactly, as TensorKit's integer dimensions do.

A catalog-bounded provider must reject any coupled sector whose complete
fusion-tree set leaves the catalog; silently keeping only the available trees
would change the tensor space.

`InfallibleGeneric<'a, R>` adapts infallible structural `FusionRule` queries
to the checked interface. Under `testing`, its rigid-symbol implementation
uses `GenericRigidSymbols::dim_scalar` for `try_dim_scalar`, which likewise
defaults to `sqrt_dim_scalar²`: override it for any integer dimension that is
not a perfect square. `Lie` instead implements the checked Generic
traits directly; its bounded interner falls back to per-call conversion when
full.

CUDA typed execution admits either admission mode with `f64` categorical
coefficients, over `f32`, `f64`, `Complex32` and `Complex64` payloads. Checked
Generic rules have the device transforms, twist, contraction, trace,
elementwise operations, inner/norm, materialize, factorizations and network
contraction. See
[backend policy](backend_policy.md) for device bounds.

## Products

`Product<Left, Right, Codec>` adapts
`fusion_symbols::product::Product<(Left::Category, Right::Category)>`.
Construct it with `Product::new(left, right)`, or
`Product::with_codec(left, right, codec)` for a custom
`ProductSectorCodec`; construction
requires the category's canonical-unit certificate and fusion and braiding
styles symtn knows. Every built-in rule,
`CategoryRule` and product implements the sealed `CategoryProvider` interface,
so products nest. Factor access and component-id packing remain in symtn.

One codec handles all four admission-mode pairs. `ProductAdmission` selects
multiplicity-free admission and `FusionAlgebraError` for two multiplicity-free
factors; any checked-Generic factor selects checked-Generic admission and
`ProductRuleError`. Outer ids are decoded before the left factor's
operation-specific admission, then the right factor's. Generic errors retain
left/right factor errors and their sources, codec errors and unrepresentable
dimensions. Product category failures retain the original fusion-symbols
error as a `CategoryFailure` source, including multiplicity overflow and
malformed symbol data.

All product mathematics, including A/B, dimensions and scalar promotion,
comes from fusion-symbols. Fusion channels vary the first factor fastest in
the factors' native category order, including generated Lie categories; they
are never sorted by encoded sector ids. Each F/R/A/B multiplicity axis varies
the last factor fastest, with row-major storage. No cross-factor fermionic sign is
added. Tensor operations use the factors' `SectorOrderKey`s for TensorKit
sector order independently of channel enumeration.

`TensorKitProductCodec` (Cantor pairing) is the default. Component order and
association are part of the Rust type, `ProductSector` label and `RuleIdentity`;
`U(1) ⊠ fZ2` and `fZ2 ⊠ U(1)` are different providers. Unlike TensorKit's flat
products, symtn retains explicit nesting.

Product construction clones factor category values; queries reconstruct objects
without a product-object cache. Generic F/R/A/B materialization allocates
product storage in fusion-symbols and copies its entries into symtn's owned
checked blocks. Scalar promotion does not widen tensor backend support:
checked-Generic tensor execution uses `f64` coefficients, on the Host and on
the device operations listed above.
Products gain no physical-dense expansion capability.

## Current typed API boundaries

Bounds are operation-specific; there is no blanket `Scalar = f64` requirement
on Host. Built-in and `CategoryRule` providers use the same public bounds.

- Multiplicity-free real-symbol rules admit supported `f32`, `f64`,
  `Complex32` and `Complex64` payloads. Checked Generic execution uses the
  checked fusion, rigid, pivotal and symbol traits named by each operation;
  on CUDA it has the operations listed above. Stacks of them neither contract
  nor have a factorization on either backend.
- A table `CategoryRule` uses `Complex64` coefficients and payloads. Its Host scope
  includes transformations, composition, planar contraction, reductions,
  structural degeneracy operations and blockwise factorizations; see the
  [planar](../symtn/tests/table_planar_contract.rs) and
  [factorization](../symtn/tests/table_factorizations.rs) tests. Weighted
  reductions and truncation reject non-real quantum dimensions. A
  multiplicity-free table rule satisfies `TensorRule<Complex64>`, so code
  generic over that bound accepts it.
- `trace_pairs` runs over the rule's own scalar and requires symmetric
  braiding; an anyonic or fusion-only table is refused with
  `UnsupportedContractionBraiding`.
- Ordinary arbitrary-axis `contract` requires symmetric braiding. For
  anyonic rules use `planar_contract` with a crossing-free specification (or
  `symtn-network`'s `planar!`, which writes it from labels), or explicit
  `transpose` followed by `compose` or `compose_into`. General table-rule
  network execution and stacked contraction and composition are not supported.
- A fusion-only table reports `NoBraiding`. Operations needing R or twist
  return a typed error before querying the provider.
- Uploading a complex-symbol payload with `place` provides storage only.
  Device operation bounds require `Scalar = f64`, excluding table rules and
  checked Generic execution. On Host, the stacked factorizations
  support the same table rules as the eager ones.

## Validating a new category

symtn validates representability and structural shapes; it does not prove
the pentagon and hexagon coherence laws. Use fusion-symbols’
`pentagon_residual` and `hexagon_residual` for those checks.

- validate F/R/A/B/dimension/twist coefficients against an independent reference,
  and record the source, gauge, and convention used;
- use exact comparisons only under the [numerical policy](testing_numerics.md);
- cover invalid IDs at every checked entry point using the provider’s typed
  error (`FusionAlgebraError::InvalidSector` on the multiplicity-free path);
- cover the unit laws if the category claims `has_canonical_unit`, and the
  associator gauge if it claims `has_trivial_associator_gauge`;
- test an admitted transform round trip and a supported composition or
  contraction: wrong channel order or style can survive per-symbol tests.

See the [adapter tests](../symtn-sectors/tests/category_rule.rs) for
constructor, identity, codec and failure cases.
