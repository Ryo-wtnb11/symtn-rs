//! Krylov solvers on symmetric tensors: the lowest eigenvalue of `h` by
//! `eigsolve` and a solution of `h x = b` by `linsolve` with CG, both with a
//! closure that writes `h x` into the solver's vector by `contract_into`.
//!
//! Run with `cargo run -p symtn --features krylov --example krylov`.

use std::sync::Arc;
use symtn::krylov::{self, Cg, Lanczos, Which, Workspace};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{ContractSpec, CpuEngine, Dest, ExecContext, GradedSpace, Runtime};
use symtn::typed::{SectorSpectrum, TensorMap};

type T = TensorMap<U1FusionRule, f64>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine: &mut dyn ExecContext = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 3), (q(1), 2)])?;
    // h = diag(2, 3, 4) on charge 0 and diag(1.5, 2.5) on charge 1.
    let spectra = [(0, vec![2.0, 3.0, 4.0]), (1, vec![1.5, 2.5])];
    let spectra = spectra.map(|(c, values)| SectorSpectrum {
        sector: q(c),
        values,
    });
    let h = T::diagonal(engine, &rt, &v, spectra)?;
    // A vector V <- () is invariant: only its charge-0 block can be nonzero,
    // so the solvers see h restricted to charge 0, whose lowest value is 2.
    let x0 = T::rand_with_seed(engine, &rt, [&v], [], 1)?;

    // y = h x, written into the solver's vector so it keeps y's storage.
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[0],
        domain: &[],
    };
    let mut op = |engine: &mut (dyn ExecContext + 'static), x: &T, y: &mut T| {
        h.contract_into(engine, x, &spec, Dest::scaled(y, 1.0, 0.0))
    };

    let mut ws = Workspace::with_capacity(engine, &x0, 5)?;
    let alg = Lanczos::new(5, 100, 1e-12);
    let (values, vectors, _) =
        krylov::eigsolve(engine, &mut op, &x0, 1, Which::SmallestReal, &alg, &mut ws)?;
    assert!((values[0] - 2.0).abs() < 1e-10);
    assert!((vectors[0].norm(engine, 2.0)? - 1.0).abs() < 1e-10);

    // h is positive definite, so CG solves (0 + 1 h) x = b.
    let b = x0;
    let mut cg_ws = Workspace::with_capacity(engine, &b, 0)?;
    let cg = Cg::new(100, 1e-12);
    let (x, info) = krylov::linsolve(engine, &mut op, &b, &b, &cg, 0.0, 1.0, &mut cg_ws)?;
    assert_eq!(info.converged, 1);
    let hx = h.contract(engine, &x, &spec)?;
    assert!(hx.axpby(engine, 1.0, &b, -1.0)?.norm(engine, 2.0)? < 1e-10);

    println!("lowest eigenvalue {}, CG steps {}", values[0], info.numiter);
    println!("krylov: assertions passed");
    Ok(())
}
