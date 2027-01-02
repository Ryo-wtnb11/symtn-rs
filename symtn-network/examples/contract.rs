//! Network contraction: one MPS environment update, `E' = A^dagger (E (x) O) A`,
//! written with `contract!` (including a `conj` operand and an existing tensor
//! to write into), as a `Network` from `network!`, as a `Network::plan` with a
//! chosen optimizer, and as a plan `Sliced` over one bond label. Then a gate on
//! two Fibonacci anyons, written with `planar!`.
//!
//! Run with `cargo run -p symtn-network --example contract`.

use symtn::sector::{charge, object, Anyon, U1};
use symtn::{Complex64, CpuEngine, Error, GradedSpace, Tensor};
use symtn_network::{
    contract, network, planar, GreedyDenseOptimizer, NetworkExecutionWorkspace, Sliced,
};

type T = Tensor<U1, f64>;

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let bond = GradedSpace::new(U1, [(charge(-1), 2), (charge(0), 3), (charge(1), 2)])?;
    let phys = GradedSpace::new(U1, [(charge(0), 1), (charge(1), 1)])?;
    let a = T::rand_with_seed(engine, [&bond, &phys], [&bond], 1)?; // site tensor
    let e = T::rand_with_seed(engine, [&bond], [&bond], 2)?; // left environment
    let o = T::rand_with_seed(engine, [&phys], [&phys], 3)?; // on-site operator

    // Index notation; conj(a) takes its labels in a's own leg order.
    let next = contract!(engine, [b; c] := conj(a)[x, p; b] * e[x; y] * o[p; s] * a[y, s; c])?;

    // The same contraction from pairwise operations.
    let (ad, eo) = (a.adjoint(engine)?, e.otimes(engine, &o)?);
    let pairwise = ad.compose(engine, &eo)?.compose(engine, &a)?;
    let scale = pairwise.norm(engine)?;
    assert!(next.sub(engine, &pairwise)?.norm(engine)? < 1e-12 * scale);

    // `=`, `+=` and `-=` write into an existing tensor. Scaling by one copies
    // `next`; a clone would share its data and be refused.
    let mut change = next.scale(engine, 1.0)?;
    contract!(engine, change[b; c] -= conj(a)[x, p; b] * e[x; y] * o[p; s] * a[y, s; c])?;
    assert!(change.norm(engine)? < 1e-12 * scale);

    // The same notation as a reusable Network and its operands, in written order.
    let (network, operands) = network!([b; c] := conj(a)[x, p; b] * e[x; y] * o[p; s] * a[y, s; c]);
    let same = network.contract(engine, &operands)?;
    assert!(same.sub(engine, &next)?.norm(engine)? < 1e-12 * scale);

    // Plan once with an optimizer, then execute (repeatedly) with a workspace.
    let planned = network.plan(&operands, &GreedyDenseOptimizer)?;
    let mut workspace = NetworkExecutionWorkspace::default();
    let executed = planned.execute(engine, &operands, &mut workspace)?;
    assert!(executed.sub(engine, &next)?.norm(engine)? < 1e-12 * scale);

    // Slicing the bond label `x` runs the plan once per piece of `x` and sums.
    let sliced = network.plan(&operands, &Sliced::labels(GreedyDenseOptimizer, ["x"]))?;
    let pieces = sliced.slices().map_or(1, |slices| slices.nslices());
    let summed = sliced.execute(engine, &operands, &mut workspace)?;
    assert!(pieces > 1 && summed.sub(engine, &next)?.norm(engine)? < 1e-12 * scale);

    let (steps, cost) = (planned.plan().steps().len(), planned.plan().total_cost());
    println!("plan: {steps} pairwise steps, cost {cost}; sliced into {pieces} pieces");

    fibonacci(engine)?;
    println!("contract: assertions passed");
    Ok(())
}

/// Anyons have no permutation of legs, so their contractions are written with
/// `planar!`, which refuses an expression that crosses legs at compile time.
fn fibonacci(engine: &mut CpuEngine) -> Result<(), Error> {
    type A = Tensor<Anyon, Complex64>;
    let site = GradedSpace::new(Anyon::fibonacci(), [(object(1), 1)])?;
    let bond = GradedSpace::new(Anyon::fibonacci(), [(object(0), 2), (object(1), 3)])?;

    // A two-site tensor, the left bond and site against the right ones. Its
    // second site stands in the domain, so that leg is the dual of `site`.
    let theta = A::rand_with_seed(engine, [&bond, &site], [&bond, &site.dual()?], 4)?;

    // A unitary gate on the two sites keeps the norm.
    let random = A::rand_with_seed(engine, [&site, &site], [&site, &site], 5)?;
    let gate = random.left_polar(engine, &[0, 1], &[2, 3])?.w;
    let next = planar!(engine, [l, a; r, b] := gate[a, b; c, d] * theta[l, c; r, d])?;
    let norm = theta.norm(engine)?;
    assert!((next.norm(engine)? - norm).abs() < 1e-12 * norm);

    // The adjoint gate undoes it.
    let back = planar!(engine, [l, c; r, d] := conj(gate)[a, b; c, d] * next[l, a; r, b])?;
    assert!(back.sub(engine, &theta)?.norm(engine)? < 1e-12 * norm);

    // Accumulate the gate into an existing tensor, without one for the product.
    let mut sum = back.scale(engine, Complex64::new(1.0, 0.0))?;
    planar!(engine, sum[l, a; r, b] += gate[a, b; c, d] * theta[l, c; r, d])?;
    let expected = back.add(engine, &next)?;
    assert!(sum.sub(engine, &expected)?.norm(engine)? < 1e-12 * norm);

    // Three factors, contracted from left to right, without open legs: the
    // overlap of `next` with the gate applied to `theta`, its norm squared.
    let overlap = planar!(engine, gate[a, b; c, d] * theta[l, c; r, d] * conj(next)[l, a; r, b])?;
    assert!((overlap.re - norm * norm).abs() < 1e-12 * norm * norm);
    Ok(())
}
