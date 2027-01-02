# symtn-network

The user-facing home of labeled tensor networks: build a `Network` from
per-operand labels and contract it with `Network::contract`, which plans
through the process-wide plan cache and runs on the caller's engine.
`contract!(&mut engine, [i; k] := a[i; j] * b[j; k])` writes the same network
in index notation, and `let (network, operands) = network!([i; k] := a[i; j] * b[j; k]);`
returns that network with its operands, for `Network::plan` and
`PlannedNetwork::execute`. To write into an existing tensor `c`:

```rust
contract!(&mut engine, c[i; k] = a[i; j] * b[j; k])?;  // c = a b
contract!(&mut engine, c[i; k] += a[i; j] * b[j; k])?; // c = c + a b
contract!(&mut engine, c[i; k] -= a[i; j] * b[j; k])?; // c = c - a b
```

These make no tensor for the result; `Network::contract_into` is the same as a
method. `NetworkIR`, `PlannedNetwork`,
`ContractionPlan`, `Network::plan`,
optimizer traits, and slicing types let expert users inspect or reuse structural plans;
symtn executes the resulting plan locally.

`planar!(&mut engine, [l, a; r, b] := gate[a, b; c, d] * theta[l, c; r, d])`
contracts tensors in the same notation without crossing legs, like
TensorKit's `@planar`. It is the macro for anyonic rules such as Fibonacci,
which `contract!` does not take; an expression that would cross legs is a
compile error. On a Fermionic rule it is the composition, without the
supertrace sign of `contract!`. Host tensors only.

Longer products run in written order, a product in parentheses first, and
without a left-hand side the result is the scalar:

```rust
let bond = planar!(&mut engine, [ip, b; i, d] := h[a, b; c, d] * x[l, c; i] * conj(x)[l, a; ip])?;
let energy = planar!(&mut engine, h[a, b; c, d] * theta[l, c; r, d] * conj(theta)[l, a; r, b])?;
```

`=`, `+=` and `-=` write into an existing tensor here too:

```rust
planar!(&mut engine, c[l, p; r, q] += d[l; r] * id[p; q])?;
```

The default host backend is `cpu-faer`; enable at least one host backend.
`omeco` adds omeco's exact and TreeSA order search
([contraction order](../docs/contraction_order.md)). `cuda` still requires a host backend.
`cgc-gen`, also on by default, provides the Lie groups beyond A1/B1/C1/D2
factors; turn it off with `default-features = false, features = ["cpu-faer"]`,
on a direct `symtn` dependency too. See `Cargo.toml` for the other flags.

Run the [contraction example](examples/contract.rs) with:

```sh
cargo run -p symtn-network --example contract
```
