//! Network contraction: one MPS environment update, `E' = A^dagger (E (x) O) A`,
//! written with `contract!` (including a `conj` operand), as an explicit
//! `Network`, and as a `Network::plan` with a chosen optimizer.
//!
//! Run with `cargo run -p symtn-network --example contract`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, GradedSpace, Runtime, TensorMap};
use symtn_network::{contract, GreedyDenseOptimizer, Network, NetworkExecutionWorkspace};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, symtn::typed::Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let bond = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(-1), 2), (q(0), 3), (q(1), 2)])?;
    let phys = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 1), (q(1), 1)])?;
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

    // An explicit Network: labels, conj flags, each operand's codomain rank,
    // and the output labels with the output's codomain rank.
    let network = Network::new(
        [
            vec!["x", "p", "b"],
            vec!["x", "y"],
            vec!["p", "s"],
            vec!["y", "s", "c"],
        ],
        [true, false, false, false],
        [2, 1, 1, 2],
        ["b", "c"],
        Some(1),
    )?;
    let operands = [&a, &e, &o, &a];
    let same = network.contract(engine, &operands)?;
    assert!(distance(&same, &next, engine)? < 1e-12 * scale);

    // Plan once with an optimizer, then execute (repeatedly) with a workspace.
    let planned = network.plan(&operands, &GreedyDenseOptimizer)?;
    let mut workspace = NetworkExecutionWorkspace::default();
    let executed = planned.execute(engine, &operands, &mut workspace)?;
    assert!(distance(&executed, &next, engine)? < 1e-12 * scale);

    let steps = planned.plan().steps().len();
    println!(
        "plan: {steps} pairwise steps, cost {}",
        planned.plan().total_cost()
    );
    println!("contract: assertions passed");
    Ok(())
}
