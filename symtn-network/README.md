# symtn-network

The user-facing home of labeled tensor networks: build a `Network` from
per-operand labels and contract it with `Network::contract`, which plans
through the process-wide plan cache and runs on the caller's engine.
`contract!(&mut engine, [i; k] := a[i; j] * b[j; k])` writes the same network
in index notation, and `let (network, operands) = network!([i; k] := a[i; j] * b[j; k]);`
returns that network with its operands, for `Network::plan` and
`PlannedNetwork::execute`. `NetworkIR`, `PlannedNetwork`,
`ContractionPlan`, `Network::plan`,
optimizer traits, and slicing types let expert users inspect or reuse structural plans;
symtn executes the resulting plan locally.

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
