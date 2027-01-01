# Persistence format

`GradedSpace::to_bytes` and `Tensor::to_bytes` (Host `Vec` storage; `f64`,
`Complex64`, `f32`, `Complex32`) write a snapshot; `from_bytes` reads it back.
The file names its rule: `from_bytes` takes no rule, the type parameter `R`
fixes only the rule family, and the parameters (modulus, group, factors) come
from the file. A Z_3 file read as `ZN` is a Z_3 tensor.

The snapshot holds semantic labels and reduced blocks. It holds no `SectorId`,
enumeration index, enum discriminant, hash input or Clebsch–Gordan
coefficient: every number written is read from a public accessor and read back
through the public constructor, which validates it.

Rules defined outside symtn (a `CategoryRule` over a user or table category)
use `to_bytes_with` / `from_bytes_with` and a `TypedPersistenceCodec`, which
supplies the rule key and the label bytes. The container below is the same for
both.

All integers are little-endian. `len` is a `u64`. A *blob* is a `len`
followed by that many bytes.

## Container (version 1)

| Part | Bytes |
|---|---|
| magic | `53 59 4D 54 4E 54 53 00` (`"SYMTNTS\0"`) |
| version | `u16` = 1; any other value is `UnsupportedVersion` |
| kind | `u8`: 1 space, 2 tensor |
| scalar | `u8`: 0 none (space), 1 `f64`, 2 `Complex64`, 3 `f32`, 4 `Complex32`; another scalar than the requested one is `ScalarMismatch`, never converted |
| rule key | blob |
| body | below |

- **Leg**: `u8` dual flag (0 or 1), `len` sector count, then per sector a
  label blob and a `u64` degeneracy. Sectors are sorted by label bytes; zero
  degeneracies and duplicate labels are rejected.
- **Space** (kind 1): one leg.
- **Tensor** (kind 2): `u8` representation: 1 dense, 2 compact diagonal,
  3 lazy adjoint (followed by `01` and the dense parent).
  - Hom-space: `len` codomain rank, `len` domain rank, the legs, codomain first.
  - Dense: `len` block count, then per block a block-key blob, `len` rank,
    one `u64` per dimension, `len` value count, the values. Blocks are sorted
    by key bytes. Values are IEEE 754 bits, first axis fastest; a complex
    value is the real part, then the imaginary part.
  - Block key: the codomain tree, then the domain tree. A tree is the coupled
    label blob; `len` and the uncoupled label blobs; `len` and the inner-line
    label blobs; `len` and one `u64` per vertex (one-based).
  - Diagonal: `len` entry count, then per entry a label blob, `len` count,
    the values; sorted by label bytes.

`DecodeLimits` bounds the input (default 2^30 bytes), the rank (64), sectors
per leg (2^20), blocks (2^20), values (2^32) and blob length (2^20); each is
checked before the allocation or rule work it would drive. Trailing bytes are
rejected.

## Built-in rule key

```
key     := "SYR1" node          ; 53 59 52 31
node    := leaf | product
leaf    := tag:u8 convention:u8 params
product := 07 node node         ; left factor, then right factor
```

| Rule | Tag | Params |
|---|---|---|
| `Trivial` | `01` | none |
| `U1` | `02` | none |
| `ZN` | `03` | modulus `u32` |
| `FermionParity` | `04` | none |
| `CU1` | `05` | none |
| `Lie` (either admission mode) | `06` | group |
| `Product` (any product codec) | `07` | two nodes, no convention |

**Convention** names the gauge of the stored F- and R-symbol values the
reduced blocks are relative to. Every family writes 1. A reader rejects a
convention it does not implement rather than reinterpreting it.

**Group** (tag `06`):

```
group := n_roots:u32 root* torus_rank:u32 n_entries:u32 entry*
root  := family:u8 rank:u32     ; A=1 B=2 C=3 D=4 G2=5 F4=6 E6=7 E7=8 E8=9
entry := row:u32 col:u32 value:i64
```

- The roots are `GroupId::root_systems()` in order; `D(2)` is family D, rank 2.
  Exceptional families carry their rank too.
- The entries are the character lattice as a row Hermite normal form over the
  coordinates (Dynkin labels, then charges): upper triangular, positive
  diagonal, `0 <= H[i,j] < H[j,j]` for `i < j`. Only entries that differ from
  the identity matrix are written, row-major. A simply connected group or a
  plain torus has none.
- A group has at most 1024 coordinates (Dynkin labels plus charges).

The admission mode of a Lie rule and the product codec are not in the key: a
multiplicity-free and a checked-Generic rule over one group write the same
file, and each reads the other's. The type argument of `from_bytes` selects the
mode: `Lie<MultiplicityFreeFusion>` or `Lie<GenericFusion>`.

## Built-in labels

| Rule | Label bytes |
|---|---|
| Trivial | none (0 bytes) |
| U(1) | charge `i32` |
| Z_N | charge `u32`, below the modulus |
| fermion parity | `u8`: 0 even, 1 odd |
| CU(1) | twice the charge `u32`, then `s` `u8`: `(0, 0)`, `(0, 1)` or `(2j > 0, 2)` |
| Lie group | one `i64` per Dynkin label in root-system order, then one `i64` per torus charge |
| product | the left label's bytes, then the right label's bytes |

SU(2) spin `j` is the single Dynkin label `2j`. Each label has exactly one
encoding. Leg order in a file is byte order, so U(1) charges are listed
`0, 1, …, −1`.

## Rejections

Decoding checks, in order and before reading any label: the key starts with
`SYR1` (`NotBuiltin`), each tag is the requested type's (`RuleMismatch`),
each convention is implemented (`UnknownConvention`), the parameters build the
rule (`MalformedKey`, `Unbuildable`; a Lie group outside A1, B1, C1 and D2
needs the `cgc-gen` feature, on by default in `symtn`), and re-encoding the rebuilt rule reproduces the
key (`ProviderMismatch`). Labels of the wrong length, a Z_N charge at or above
the modulus, `i32::MIN`, an invalid CU(1) pair and a Lie label the group does
not admit are `MalformedLabel`. All of these are `PersistedRuleError`s inside
`DecodeError::Codec`, except `ProviderMismatch`.

## Examples

U(1) rule key: `53 59 52 31 02 01`. Z_3: `53 59 52 31 03 01 03 00 00 00`.
Fermion parity ⊠ U(1): `53 59 52 31 07 04 01 02 01`, and the label of
(odd, −1) is `01 FF FF FF FF`. SU(2):

```
53 59 52 31      "SYR1"
06 01            Lie group, convention 1
01 00 00 00      1 root system
01 01 00 00 00   A, rank 1
00 00 00 00      torus rank 0
00 00 00 00      0 lattice entries
```

U(2), whose lattice is generated by `(1, 1)` and `(0, 2)`, has torus rank 1
and two entries: `H[0,1] = 1`, `H[1,1] = 2`.

The space `U1(0 => 2, 1 => 1, -1 => 1)`, not dual, is 95 bytes:

```
53 59 4D 54 4E 54 53 00                           magic
01 00                                             version 1
01                                                kind: space
00                                                scalar: none
06 00 00 00 00 00 00 00  53 59 52 31 02 01        rule key
00                                                not dual
03 00 00 00 00 00 00 00                           3 sectors
04 00 00 00 00 00 00 00  00 00 00 00  02 00 00 00 00 00 00 00    charge  0, degeneracy 2
04 00 00 00 00 00 00 00  01 00 00 00  01 00 00 00 00 00 00 00    charge +1, degeneracy 1
04 00 00 00 00 00 00 00  FF FF FF FF  01 00 00 00 00 00 00 00    charge −1, degeneracy 1
```

A one-leg fusion tree has one uncoupled label, no inner line and no vertex,
so the block key of coupled sector `c` in a tensor `V ← V` is
`L(c) 01 00×7 L(c) 00×8 00×8`, twice, where `L(c)` is the label blob of `c`.
The golden tests in `symtn/tests/builtin_persistence.rs` (this U(1) space and
an SU(2) tensor) are the reference bytes.
