//! The `cuda` feature is additive: every typed method unified over storage
//! has one definition per name, so its path form resolves with and
//! without `cuda`. CI's `cuda-check` compiles this file under `cuda`, where a
//! Host/CUDA twin pair would be `E0034`-ambiguous.
//!
//! Every method unified over storage has a row here.

use symtn::sector::charge;
use symtn::Dest;

use symtn::sector::U1;
use symtn::{
    ContractSpec, Direction, Eigh, GradedSpace, HermitianTol, LegSelection, Qr, StackedTensor, Svd,
    Tensor,
};

#[test]
fn unified_methods_resolve_in_path_form() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2)]).unwrap();
    let t: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v]).unwrap();

    // Reductions.
    assert_eq!(Tensor::norm_with(&t, engine, f64::INFINITY).unwrap(), 1.0);
    assert_eq!(Tensor::inner(&t, engine, &t).unwrap(), 2.0);

    // Elementwise.
    let twice = Tensor::scale(&t, engine, 2.0).unwrap();
    let sum = Tensor::axpby(&t, engine, 1.0, &t, 1.0).unwrap();
    assert_eq!(sum.dense_data().unwrap(), twice.dense_data().unwrap());
    let mut zero = Tensor::zeros_like(&t, engine).unwrap();
    assert_eq!(Tensor::norm(&zero, engine).unwrap(), 0.0);
    Tensor::axpby_into(&t, engine, Dest::scaled(&mut zero, 2.0, 0.0)).unwrap();
    assert_eq!(zero.dense_data().unwrap(), twice.dense_data().unwrap());

    // Compact factors.
    let Svd { s, .. } = Tensor::svd_compact(&t, engine, &[0], &[1]).unwrap();
    assert!((Tensor::norm(&s, engine).unwrap() - 2f64.sqrt()).abs() < 1e-12);
    let Qr { r, .. } = Tensor::qr_compact(&t, engine, &[1], &[0]).unwrap();
    assert!((Tensor::norm(&r, engine).unwrap() - 2f64.sqrt()).abs() < 1e-12);

    // `eigh_full`.
    let Eigh { d, .. } = Tensor::eigh_full(&t, engine, &[0], &[1], HermitianTol::DEFAULT).unwrap();
    assert!((Tensor::norm(&d, engine).unwrap() - 2f64.sqrt()).abs() < 1e-12);

    // Twist.
    let twisted = Tensor::twist(&t, engine, &[0], Direction::Forward).unwrap();
    assert_eq!(twisted.dense_data().unwrap(), t.dense_data().unwrap());

    // Adjoint and materialize.
    let adjoint = Tensor::adjoint(&t, engine).unwrap();
    let owned = Tensor::materialize(&adjoint, engine).unwrap();
    assert_eq!(owned.dense_data().unwrap(), t.dense_data().unwrap());
    // `t` is the identity, so `t ∘ t^H` is `t`.
    assert_eq!(
        t.compose(engine, &adjoint).unwrap().dense_data().unwrap(),
        t.dense_data().unwrap()
    );

    // Transforms. `t` is the rank-(1,1) identity, which every one of
    // these leg motions maps to itself.
    let swapped = Tensor::permute(&t, engine, &[1], &[0]).unwrap();
    assert_eq!(swapped.dense_data().unwrap(), t.dense_data().unwrap());
    let braided = Tensor::braid(&t, engine, &[1], &[0], &[0, 1]).unwrap();
    assert_eq!(braided.dense_data().unwrap(), t.dense_data().unwrap());
    let transposed = Tensor::transpose(&t, engine, &[1], &[0]).unwrap();
    let back = Tensor::repartition(&transposed, engine, 1).unwrap();
    assert_eq!(back.dense_data().unwrap(), transposed.dense_data().unwrap());
    let mut into = Tensor::zeros_like(&swapped, engine).unwrap();
    Tensor::permute_into(&t, engine, &[1], &[0], Dest::overwrite(&mut into)).unwrap();
    Tensor::braid_into(&t, engine, &[1], &[0], &[0, 1], Dest::accumulate(&mut into)).unwrap();
    assert_eq!(into.dense_data().unwrap(), twice.dense_data().unwrap());
    let mut into = Tensor::zeros_like(&transposed, engine).unwrap();
    Tensor::transpose_into(&t, engine, &[1], &[0], Dest::overwrite(&mut into)).unwrap();
    Tensor::repartition_into(&transposed, engine, Dest::accumulate(&mut into)).unwrap();
    assert_eq!(
        into.dense_data().unwrap(),
        Tensor::scale(&transposed, engine, 2.0)
            .unwrap()
            .dense_data()
            .unwrap()
    );

    // Contract. `t` is the identity, so `t · t = t ∘ t = t`.
    let spec = ContractSpec::new(&[1], &[0], &[0], &[1]);
    let product = Tensor::contract(&t, engine, &t, spec).unwrap();
    assert_eq!(product.dense_data().unwrap(), t.dense_data().unwrap());
    let composed = Tensor::compose(&t, engine, &t).unwrap();
    assert_eq!(composed.dense_data().unwrap(), t.dense_data().unwrap());
    let mut into = Tensor::zeros_like(&t, engine).unwrap();
    Tensor::contract_into(&t, engine, &t, spec, Dest::scaled(&mut into, 2.0, 0.0)).unwrap();
    assert_eq!(into.dense_data().unwrap(), twice.dense_data().unwrap());

    // Trace. The trace of the rank-2 identity is its dimension.
    let traced = Tensor::trace_pairs(&t, engine, &[(0, 1)]).unwrap();
    assert_eq!(traced.scalar(engine).unwrap(), 2.0);
    let mut into = Tensor::zeros_like(&traced, engine).unwrap();
    Tensor::trace_pairs_into(&t, engine, &[(0, 1)], Dest::scaled(&mut into, 2.0, 0.0)).unwrap();
    assert_eq!(into.scalar(engine).unwrap(), 4.0);

    // The same over a one-member stack of `t`.
    let stack = StackedTensor::pack(&[&t]).unwrap();
    let mut dst = StackedTensor::pack(&[&zero]).unwrap();
    StackedTensor::contract_into(&stack, engine, &stack, spec, Dest::overwrite(&mut dst)).unwrap();
    for out in [
        StackedTensor::contract(&stack, engine, &stack, spec).unwrap(),
        StackedTensor::compose(&stack, engine, &stack).unwrap(),
        dst,
    ] {
        assert_eq!(
            out.member(engine, 0).unwrap().dense_data().unwrap(),
            t.dense_data().unwrap()
        );
    }

    // Stacked member movement and eigendecomposition.
    let pair = StackedTensor::select(&stack, engine, &[0, 0]).unwrap();
    assert_eq!(pair.len(), 2);
    assert_eq!(
        pair.member(engine, 1).unwrap().dense_data().unwrap(),
        t.dense_data().unwrap()
    );
    let first = LegSelection::new(&v, [(charge(0), 0..1)]).unwrap();
    let corner = StackedTensor::restrict_leg(&stack, engine, &[(0, &first), (1, &first)]).unwrap();
    assert_eq!(
        corner.member(engine, 0).unwrap().dense_data().unwrap(),
        &[1.0]
    );
    let Eigh { d, .. } =
        StackedTensor::eigh_full(&stack, engine, &[0], &[1], HermitianTol::DEFAULT).unwrap();
    let spectra = StackedTensor::diagview(&d, engine).unwrap();
    assert_eq!(spectra[0].values, [1.0, 1.0]);
}
