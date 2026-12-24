//! The one failure rule of every batched CUDA plan: a failed `execute` or
//! `execute_into` leaves `take_output() == None`, and the next valid call on
//! the same workspace succeeds and equals eager per member. Backend faults
//! cannot be injected into the CUDA provider, so these cover validation and
//! member rejection, the errors a device call can be driven into from the
//! public API.

use crate::prepared;
use symtn::Dest;

#[allow(unused_imports)]
use num_complex::{Complex32, Complex64};

use symtn::sector::U1FusionRule;
use symtn::{ComposePlan, ContractPlan, ContractSpec, Error, StackedTensorMap, TensorMap};

use prepared::{members, u1_legs};

const COUNT: usize = 3;

fn assert_close(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= 1e-12 * (1.0 + e.abs()),
            "{label}: {a} vs {e}"
        );
    }
}

type Operands = (
    StackedTensorMap<U1FusionRule, f64>,
    StackedTensorMap<U1FusionRule, f64>,
);

/// `lhs: [v, v] <- [w]` and `rhs: [w] <- [v]` stacks of `COUNT` members.
fn operands() -> Operands {
    let (v, w) = u1_legs();
    (
        StackedTensorMap::pack(&members::<_, f64>(&[&v, &v], &[&w], COUNT, 1)).unwrap(),
        StackedTensorMap::pack(&members::<_, f64>(&[&w], &[&v], COUNT, 2)).unwrap(),
    )
}

/// A destination of the wrong member count, rejected before any write.
fn short_destination(codomain_order: [usize; 2]) -> StackedTensorMap<U1FusionRule, f64> {
    let (v, _) = u1_legs();
    let legs = [&v, &v];
    let codomain = [legs[codomain_order[0]], legs[codomain_order[1]]];
    StackedTensorMap::pack(&members::<_, f64>(&codomain, &[&v], 1, 3)).unwrap()
}

/// Eager per member without the spy.
fn eager_members(
    mut f: impl FnMut(
        &TensorMap<U1FusionRule, f64>,
        &TensorMap<U1FusionRule, f64>,
    ) -> TensorMap<U1FusionRule, f64>,
) -> Vec<Vec<f64>> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (lhs, rhs) = operands();
    (0..COUNT)
        .map(|i| {
            f(
                &lhs.member(engine, i).unwrap(),
                &rhs.member(engine, i).unwrap(),
            )
            .dense_data()
            .unwrap()
            .to_vec()
        })
        .collect()
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::prepared::eigh::hermitian_members;
    use symtn::error::BatchError;
    use symtn::{CudaStorage, EighFullPlan, Engine, HermitianTol};

    fn host_members(
        engine: &mut dyn Engine,
        stack: &StackedTensorMap<U1FusionRule, f64, CudaStorage<f64>>,
    ) -> Vec<Vec<f64>> {
        let host = stack.place(&mut symtn::CpuEngine::serial()).unwrap();
        (0..host.len())
            .map(|i| {
                host.member(engine, i)
                    .unwrap()
                    .dense_data()
                    .unwrap()
                    .to_vec()
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a real CUDA device"]
    fn cuda_compose_and_contract_failures_leave_no_output() {
        let engine = &mut symtn::CpuEngine::serial();
        let cuda = &mut crate::common::cuda_engine();
        let expected = eager_members(|a, b| a.compose(engine, b).unwrap());
        let (lhs, rhs) = operands();
        let (lhs, rhs) = (lhs.place(cuda).unwrap(), rhs.place(cuda).unwrap());

        let plan = ComposePlan::new(cuda, &lhs, &rhs).unwrap();
        let mut workspace = plan.workspace().unwrap();
        plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
        assert!(plan.execute(cuda, &rhs, &lhs, &mut workspace).is_err());
        assert!(workspace.take_output().is_none(), "compose mismatch");
        let output = plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
        for (actual, expected) in host_members(engine, output).iter().zip(&expected) {
            assert_close("cuda compose", actual, expected);
        }
        let mut short = short_destination([0, 1]).place(cuda).unwrap();
        assert!(plan
            .execute_into(
                cuda,
                &lhs,
                &rhs,
                &mut workspace,
                Dest::overwrite(&mut short)
            )
            .is_err());
        assert!(workspace.take_output().is_none(), "compose execute_into");

        for (codomain, label) in [([0, 1], "direct"), ([1, 0], "copyC")] {
            let spec = ContractSpec::new(&[2], &[0], &codomain, &[2]);
            let expected = eager_members(|a, b| a.contract(engine, b, spec).unwrap());
            let plan = ContractPlan::new(cuda, &lhs, &rhs, spec).unwrap();
            let mut workspace = plan.workspace().unwrap();
            plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
            assert!(plan.execute(cuda, &rhs, &lhs, &mut workspace).is_err());
            assert!(workspace.take_output().is_none(), "{label} mismatch");
            let output = plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
            for (actual, expected) in host_members(engine, output).iter().zip(&expected) {
                assert_close(label, actual, expected);
            }
            let mut short = short_destination(codomain).place(cuda).unwrap();
            assert!(plan
                .execute_into(
                    cuda,
                    &lhs,
                    &rhs,
                    &mut workspace,
                    Dest::overwrite(&mut short)
                )
                .is_err());
            assert!(workspace.take_output().is_none(), "{label} execute_into");
            plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
            assert!(workspace.take_output().is_some(), "{label} recovered");
        }
    }

    #[test]
    #[ignore = "requires a real CUDA device"]
    fn cuda_eigh_failures_leave_no_output() {
        let engine = &mut symtn::CpuEngine::serial();
        let cuda = &mut crate::common::cuda_engine();
        let (v, w) = u1_legs();
        let good = hermitian_members(&[&v], COUNT, 7);
        let mut bad = good.clone();
        bad[1] = members::<_, f64>(&[&v], &[&v], 1, 12).remove(0);
        let good = StackedTensorMap::pack(&good).unwrap().place(cuda).unwrap();
        let bad = StackedTensorMap::pack(&bad).unwrap().place(cuda).unwrap();
        let other = StackedTensorMap::pack(&members::<_, f64>(&[&v], &[&w], 2, 9))
            .unwrap()
            .place(cuda)
            .unwrap();
        let plan = EighFullPlan::new(cuda, &good, &[0], &[1], HermitianTol::DEFAULT).unwrap();
        let mut workspace = plan.workspace().unwrap();
        let first = {
            let output = plan.execute(cuda, &good, &mut workspace).unwrap();
            (
                host_members(engine, output.d),
                host_members(engine, output.v),
            )
        };
        assert!(matches!(
            plan.execute(cuda, &other, &mut workspace).map(|_| ()),
            Err(BatchError::Operation(Error::BatchSignatureMismatch { .. }))
        ));
        assert!(workspace.take_output().is_none(), "signature mismatch");
        plan.execute(cuda, &good, &mut workspace).unwrap();
        assert!(matches!(
            plan.execute(cuda, &bad, &mut workspace).map(|_| ()),
            Err(BatchError::MemberRejected { .. })
        ));
        assert!(workspace.take_output().is_none(), "member rejection");
        let output = plan.execute(cuda, &good, &mut workspace).unwrap();
        assert_eq!(
            (
                host_members(engine, output.d),
                host_members(engine, output.v)
            ),
            first
        );
    }
}
