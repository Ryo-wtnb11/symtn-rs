//! A stacked Host `eigh_full` under an injected dense fault: the call fails
//! as a whole, and the next one on the same engine equals eager per member.
//! The oracle is eager per member without injection, over the same member
//! data.

use super::*;
use crate::sector::charge;
use crate::typed::{BatchError, StackedTensorMap};

const COUNT: usize = 3;

fn u1_leg() -> GradedSpace<U1FusionRule> {
    GradedSpace::new(
        U1FusionRule,
        [(charge(-1), 2), (charge(0), 1), (charge(1), 3)],
    )
    .unwrap()
}

/// `count` tensors `codomain <- domain` with dyadic entries, distinct per
/// member and per `salt`.
fn members(
    codomain: &[&GradedSpace<U1FusionRule>],
    domain: &[&GradedSpace<U1FusionRule>],
    count: usize,
    salt: usize,
) -> Vec<TensorMap<U1FusionRule, f64>> {
    let engine = &mut crate::typed::CpuEngine::serial();
    (0..count)
        .map(|member| {
            let mut next = 1000 * member + 100 * salt;
            TensorMap::from_subblock_fn(
                engine,
                codomain.iter().copied(),
                domain.iter().copied(),
                |_, _| {
                    next += 1;
                    ((next * 37) % 17) as f64 / 8.0 - 1.0
                },
            )
            .unwrap()
        })
        .collect()
}

/// `count` Hermitian tensors `X + X^H` over `codomain <- codomain`, with
/// dyadic entries (so the sum is exactly symmetric), distinct per member.
fn hermitian_members(
    codomain: &[&GradedSpace<U1FusionRule>],
    count: usize,
    salt: usize,
) -> Vec<TensorMap<U1FusionRule, f64>> {
    let engine = &mut crate::typed::CpuEngine::serial();
    members(codomain, codomain, count, salt)
        .into_iter()
        .map(|x| {
            let adjoint = x.adjoint(engine).unwrap();
            x.axpby(engine, 1.0, &adjoint, 1.0).unwrap()
        })
        .collect()
}

/// While the returned guard lives, dense work runs on a spy whose
/// first call to any of `kernels` fails with a backend error.
fn inject_fault(kernels: &'static [Kernel]) -> (Arc<SpyCounts>, probe::DenseInjection) {
    let counts = Arc::new(SpyCounts::default());
    let spy = SpyExecutor::counting(&counts).failing(kernels, Some(1), "injected backend fault");
    let dense = probe::inject_dense(Box::new(spy));
    (counts, dense)
}

fn assert_members(label: &str, stack: &StackedTensorMap<U1FusionRule, f64>, expected: &[Vec<f64>]) {
    let engine = &mut crate::typed::CpuEngine::serial();
    assert_eq!(stack.len(), expected.len(), "{label}");
    for (member, expected) in expected.iter().enumerate() {
        let actual = stack.member(engine, member).unwrap();
        let actual = actual.dense_data().unwrap();
        assert_eq!(actual.len(), expected.len(), "{label} member {member}");
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= 1e-12 * (1.0 + e.abs()),
                "{label} member {member}: {a} vs {e}"
            );
        }
    }
}

/// An executor's own `NumericalFailure` is an operation error of the batch,
/// not a member fault: only symtn's nonfinite-eigenvalue check names a
/// member.
#[test]
fn an_executor_numerical_failure_is_not_a_member_fault() {
    let engine = &mut crate::typed::CpuEngine::serial();
    let v = u1_leg();
    let counts = Arc::new(SpyCounts::default());
    let spy = SpyExecutor::counting(&counts).failing_numerically(
        Kernel::EIGH,
        Some(1),
        "injected numerical fault",
    );
    let _dense = probe::inject_dense(Box::new(spy));
    let stack = StackedTensorMap::pack(&hermitian_members(&[&v], COUNT, 7)).unwrap();
    assert!(matches!(
        stack.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT),
        Err(BatchError::Operation(Error::Operation(error)))
            if matches!(
                *error,
                symtn::error::OperationError::Dense(DenseError::NumericalFailure { .. })
            )
    ));
    assert!(counts.of(Kernel::EIGH) > 0, "the fault was the executor's");
}

#[test]
fn the_call_after_a_failed_eigh_equals_eager() {
    let engine = &mut crate::typed::CpuEngine::serial();
    let v = u1_leg();
    let expected: Vec<_> = hermitian_members(&[&v], COUNT, 7)
        .iter()
        .map(|input| {
            let Eigh { d, v } = input
                .eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)
                .unwrap();
            (
                d.materialize(engine)
                    .unwrap()
                    .dense_data()
                    .unwrap()
                    .to_vec(),
                v.dense_data().unwrap().to_vec(),
            )
        })
        .collect();
    let (counts, _dense) = inject_fault(Kernel::EIGH);
    let stack = StackedTensorMap::pack(&hermitian_members(&[&v], COUNT, 7)).unwrap();
    assert!(matches!(
        stack.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT),
        Err(BatchError::Operation(_))
    ));
    assert!(counts.of(Kernel::EIGH) > 0, "the fault was the backend's");
    let Eigh { d, v } = stack
        .eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)
        .unwrap();
    let (ds, vs): (Vec<_>, Vec<_>) = expected.into_iter().unzip();
    assert_members("d", &d, &ds);
    assert_members("v", &v, &vs);
}
