//! Typed errors: a space mismatch, a group error recovered by its type,
//! invalid arguments, and an `Unsupported` error whose
//! `Alternative::Materialize` names the call that makes the operation valid.
//!
//! Run with `cargo run -p symtn --example errors`.

use symtn::error::Alternative;
use symtn::sector::{charge, GroupError, GroupId, U1};
use symtn::{CpuEngine, Error, GradedSpace, Tensor, Truncation};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    let w = GradedSpace::new(U1, [(charge(0), 3)])?;
    let a = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&v], 1)?;
    let b = Tensor::<_, f64>::rand_with_seed(engine, [&w], [&w], 2)?;

    // Composing V <- V after W <- W: the inner spaces differ. The message is
    // the cause's; the variant holds the cause as a value to match on.
    let mismatch = a.compose(engine, &b).unwrap_err();
    assert!(matches!(mismatch, Error::Operation(_)));
    println!("compose: {mismatch}");

    // `External` keeps an error of another kind, type included.
    let external = Error::from(GroupId::su(0).unwrap_err());
    assert!(matches!(&external, Error::External(cause) if cause.is::<GroupError>()));
    println!("SU(0): {external}");

    // Normalizing the zero tensor has no answer.
    let zero = a.zeros_like(engine)?;
    let invalid = zero.normalize(engine).unwrap_err();
    println!("normalize: {invalid}");
    assert!(matches!(invalid, Error::InvalidArgument(_)));

    // An option value is plain data; the operation that uses it rejects it.
    let negative = a
        .svd_trunc(engine, &[0], &[1], &Truncation::relative_error(-1.0))
        .map(drop)
        .unwrap_err();
    println!("svd_trunc with relative_error(-1): {negative}");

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
