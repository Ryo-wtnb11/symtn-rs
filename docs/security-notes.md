# Notes on documented behavior related to security (draft)

> **Status: draft for review. This is not symtn's security policy, and nothing
> here is an official security statement.** It collects behavior that the
> repository's documents already describe. It gives no security guarantee. No
> security audit was made for it, and its statements were not checked against
> the code or by tests.

## Scope and limits of these notes

The notes are based on:

- `README.md`, `symtn/README.md`, `AGENTS.md` and `REPOSITORY_RULES.md`;
- in `docs/`: `README.md`, `complexity_parity_policy.md`,
  `contraction_order.md`, `design.md`, `krylov.md`, `layering.md`,
  `persistence.md`, `provider_interface.md`, `sector_id_compatibility.md`,
  `tensorkit-differences.md` and `testing_numerics.md`;
- `docs/backend_policy.md`, read only in part.

No security policy was found in these documents. That does not mean that one is
undecided: a decision may exist elsewhere, and whether one does is unknown.
Policy matters are outside these notes and need a maintainer. The notes do not
supply a contact or a commitment.

The notes are not a complete list of behavior or risks. Do not read the presence
or absence of a topic as a statement that a risk is present, absent or handled.

## Documented behavior

The sources describe the following as ordinary behavior. They do not present it
as security protection.

### Reading saved spaces and tensors

[Persistence](persistence.md) describes `from_bytes`:

- `DecodeLimits` bounds the input size, rank, sectors per leg, blocks, values
  and blob length. Each limit is checked before the allocation or rule work it
  would drive. The defaults are listed under
  [Container](persistence.md#container-version-1).
- Trailing bytes, unsupported versions and a scalar type other than the
  requested one are rejected.
- The built-in rule key is checked before any label is read, and malformed
  labels are rejected with typed errors.
  ([Rejections](persistence.md#rejections))

Rules defined outside symtn use a `TypedPersistenceCodec` that supplies the rule
key and label bytes. ([Persistence](persistence.md))

These statements describe the format and its checks. They are not a claim that
input from any source is safe to read.

### Saved contraction plans

These are separate from saved tensors:

- `symtn_network::plan_cache::{save, load}` persists optimizer output.
  ([Sector IDs](sector_id_compatibility.md#caches))
- `SlicedPlan::to_text()` saves a sliced plan, and a `SlicedPlan` passed to
  `Network::plan` replays it.
  ([Contraction order](contraction_order.md#slicing))
- `Network::plan` validates the order of a given `ContractionPlan` against the
  operands.
  ([Contraction order](contraction_order.md#an-order-from-cotengra-or-another-planner))

### Provider data

- The sectors adapter checks the storage length and axes of returned F/R/A/B
  data. ([Outer multiplicity](provider_interface.md#outer-multiplicity))
- symtn does not prove that a category satisfies the pentagon and hexagon laws;
  the document names fusion-symbols' residual functions for those checks.
  ([Validating a new category](provider_interface.md#validating-a-new-category))
- Provider queries have preconditions. Infallible `FusionRule` queries may panic
  outside their domain, and F, R, A and B symbols are defined only on admissible
  fusion configurations.
  ([`FusionRule`](provider_interface.md#1-fusionrule),
  [Multiplicity-free coefficients](provider_interface.md#multiplicity-free-coefficients))
- Fusion styles are claims that the engine acts on, so a wrong declaration can
  give wrong results. ([`FusionRule`](provider_interface.md#1-fusionrule))

### Engines, devices and shared state

- An engine broken by an earlier panic is refused with a typed error.
  ([Backend policy](backend_policy.md#parallel-execution))
- The document says that a device operation refuses a payload that its engine
  does not own, and that a missing device implementation never becomes a silent
  Host fallback.
  ([Backend policy](backend_policy.md#storage-and-capability-bounds))
- Structure caches and the network plan cache are process-wide.
  ([Design](design.md#public-model))
- Destination methods do not provide general transactional rollback after
  execution starts; each method documents its error guarantees.
  ([Design](design.md#reuse-and-placement))

### Local configuration file

symtn can read a machine profile from the path in `SYMTN_MACHINE_PROFILE`, or
else from the user's configuration directory. The value `off` disables it. The
document says that symtn never writes the file, that it ignores entries that do
not match or parse, and that the tables change only speed and rounding.
([Backend policy](backend_policy.md#parallel-execution))

## Development rules in the documents

These are instructions to contributors and agents, not guarantees about the
code. Whether past changes followed them was not checked.

- Add an independent reviewer for unsafe code. ([AGENTS.md](../AGENTS.md))
- Do not edit or update a dependency without explicit approval from the user who
  directs the work. Here "user" is read as the person instructing the agent, not
  a user of the symtn library; `AGENTS.md` does not define the word.
  ([AGENTS.md](../AGENTS.md))
- Final review lanes must inspect the same immutable commit and record its full
  SHA. ([Repository rules](../REPOSITORY_RULES.md))
