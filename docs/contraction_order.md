# Contraction order

`symtn-network` plans with `GreedyDenseOptimizer` by default: deterministic,
cheap, and the order `Network::contract` and the plan cache use.
`LabelOrderDenseOptimizer` contracts labels in a given order.

## omeco (feature `omeco`)

`OmecoOptimizer::Exhaustive` (small networks: least pair cost within each
connected component among trees whose joins share an open label; components
are then joined greedily by outer products, smallest outputs first; no
whole-network optimality) and
`OmecoOptimizer::TreeSa(TreeSA)` (`TreeSA` and its config types are re-exported
in `symtn_network::omeco`) wrap the
[omeco](https://crates.io/crates/omeco) crate. Pass one to `Network::plan`;
no default path runs it. Its ties are not deterministic across processes
(omeco iterates a `std` `HashMap`), and TreeSA runs on the global rayon pool.
Wrap it in `Sliced` to slice the order it returns (below).

## An order from cotengra or another planner

symtn does not call Python. Run cotengra in the application, take its
active-pair path (opt_einsum format: positions in the shrinking list of live
tensors, results appended), and build the plan with
`ContractionPlan::from_active_pair_path`; its rustdoc has the Python and Rust
sides. `Network::plan(&tensors, &plan)` validates the order against the
operands. `Sliced` slices that order too (below).

## Slicing

`Sliced` wraps any optimizer, including a chosen `ContractionPlan`, and
chooses the sliced labels on the order it returns:

```rust
network.plan(&tensors, &Sliced::labels(GreedyDenseOptimizer, ["a", "x"]))?;
network.plan(&tensors, &Sliced::to_width(GreedyDenseOptimizer, 1 << 24, SliceLabels::InternalOnly))?;
```

`to_width` slices greedily (Gray & Kourtis 2021, §4.7) until the largest
intermediate has at most that many elements in the dense cost model (the
product of the total leg dimensions, an upper bound on a symmetric
intermediate's stored elements); `SliceLabels` says whether open output labels
may be sliced. An order that already fits, or an empty label list, plans
unsliced; an unreachable target is `ContractError::SliceWidthUnreachable`.
`PlannedNetwork::slices` has the symmetric pieces and
`PlannedNetwork::slice_plan` the dense decision; `SlicedPlan::new(plan,
slice_plan).to_text()` saves it, and a `SlicedPlan` passed to `Network::plan`
replays it. `NetworkExecutionWorkspace::with_payload_ceiling` bounds the
measured payload of a sliced execution. `Network::contract` does not slice.
