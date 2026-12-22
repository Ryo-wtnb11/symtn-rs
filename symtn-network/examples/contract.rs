//! Network contraction: one MPS environment update, `E' = A^dagger (E (x) O) A`,
//! written with `contract!` (including a `conj` operand), as a `Network` from
//! `network!`, as a `Network::plan` with a chosen optimizer, and as a plan
//! `Sliced` over one bond label.
//!
//! Run with `cargo run -p symtn-network --example contract`.

use symtn::sector::{charge, U1FusionRule};
use symtn::typed::{CpuEngine, Error, GradedSpace, Runtime, TensorMap};
use symtn_network::{contract, network, GreedyDenseOptimizer, NetworkExecutionWorkspace, Sliced};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let bond = GradedSpace::new(
        U1FusionRule,
        [(charge(-1), 2), (charge(0), 3), (charge(1), 2)],
    )?;
    let phys = GradedSpace::new(U1FusionRule, [(charge(0), 1), (charge(1), 1)])?;
    let a = T::rand_with_seed(engine, &rt, [&bond, &phys], [&bond], 1)?; // site tensor
    let e = T::rand_with_seed(engine, &rt, [&bond], [&bond], 2)?; // left environment
    let o = T::rand_with_seed(engine, &rt, [&phys], [&phys], 3)?; // on-site operator

    // Index notation; conj(a) takes its labels in a's own leg order.
    let next = contract!(engine, [b; c] := conj(a)[x, p; b] * e[x; y] * o[p; s] * a[y, s; c])?;

    // The same contraction from pairwise operations.
    let (ad, eo) = (a.adjoint(engine)?, e.otimes(engine, &o)?);
    let pairwise = ad.compose(engine, &eo)?.compose(engine, &a)?;
    let scale = pairwise.norm(engine, 2.0)?;
    assert!(distance(&next, &pairwise, engine)? < 1e-12 * scale);

    // The same notation as a reusable Network and its operands, in written order.
    let (network, operands) = network!([b; c] := conj(a)[x, p; b] * e[x; y] * o[p; s] * a[y, s; c]);
    let same = network.contract(engine, &operands)?;
    assert!(distance(&same, &next, engine)? < 1e-12 * scale);

    // Plan once with an optimizer, then execute (repeatedly) with a workspace.
    let planned = network.plan(&operands, &GreedyDenseOptimizer)?;
    let mut workspace = NetworkExecutionWorkspace::default();
    let executed = planned.execute(engine, &operands, &mut workspace)?;
    assert!(distance(&executed, &next, engine)? < 1e-12 * scale);

    // Slicing the bond label `x` runs the plan once per piece of `x` and sums.
    let sliced = network.plan(&operands, &Sliced::labels(GreedyDenseOptimizer, ["x"]))?;
    let pieces = sliced.slices().map_or(1, |slices| slices.nslices());
    let summed = sliced.execute(engine, &operands, &mut workspace)?;
    assert!(pieces > 1 && distance(&summed, &next, engine)? < 1e-12 * scale);

    let (steps, cost) = (planned.plan().steps().len(), planned.plan().total_cost());
    println!("plan: {steps} pairwise steps, cost {cost}; sliced into {pieces} pieces");
    println!("contract: assertions passed");
    Ok(())
}
