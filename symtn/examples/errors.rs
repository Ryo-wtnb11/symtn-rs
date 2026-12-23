//! Typed errors: a space mismatch, invalid arguments, and an `Unsupported`
//! error whose `Alternative::Materialize` names the call that makes the
//! operation valid.
//!
//! Run with `cargo run -p symtn --example errors`.

use symtn::sector::{charge, U1FusionRule};
use symtn::typed::{Alternative, CpuEngine, Error, GradedSpace, Runtime, TensorMap, Truncation};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    let w = GradedSpace::new(U1FusionRule, [(charge(0), 3)])?;
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v], [&v], 1)?;
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&w], [&w], 2)?;

    // Composing V <- V after W <- W: the inner spaces differ.
    let mismatch = a.compose(engine, &b).unwrap_err();
    let Error::Operation(cause) = &mismatch else {
        panic!("expected Operation, got {mismatch:?}")
    };
    println!("compose: {mismatch}: {cause}");

    // Normalizing the zero tensor has no answer.
    let zero = a.zeros_like(engine)?;
    let invalid = zero.normalize(engine, 2.0).unwrap_err();
    println!("normalize: {invalid}");
    assert!(matches!(invalid, Error::InvalidArgument(_)));

    // An option value is plain data; the operation that uses it rejects it.
    let negative = a
        .svd_trunc(engine, &[0], &[1], &Truncation::relative_error(-1.0))
        .map(drop)
        .unwrap_err();
    let Error::Operation(cause) = &negative else {
        panic!("expected Operation, got {negative:?}")
    };
    println!("svd_trunc with relative_error(-1): {cause}");

    // An adjoint is a lazy view: its entries are not stored densely, and the
    // error says which call stores them.
    let lazy = a.adjoint(engine)?;
    match lazy.dense_data() {
        Err(Error::Unsupported {
            alternative: Alternative::Materialize,
            operation,
        }) => {
            println!("{operation} on a lazy adjoint: materialize first");
            let stored = lazy.materialize(engine)?;
            assert_eq!(stored.dense_data()?.len(), 4);
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }

    println!("errors: assertions passed");
    Ok(())
}
