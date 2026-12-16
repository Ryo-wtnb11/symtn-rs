//! SVD factorization tests.

use super::*;

mod checked;
mod compact;
mod derived;
mod full;

/// The dense executor of a stage that must not run, counting the leases.
pub(super) struct CountingLease<'a>(pub(super) &'a Cell<usize>);

impl ExecutorLease for CountingLease<'_> {
    type Executor = symtn_dense::DefaultDenseExecutor;

    fn run<T>(self, stage: impl FnOnce(&mut Self::Executor) -> T) -> T {
        self.0.set(self.0.get() + 1);
        stage(&mut symtn_dense::DefaultDenseExecutor::new())
    }
}

#[test]
fn factorization_without_adjoint_route_refuses_lazy_adjoint_before_leasing() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let bound = bound_tensor(
        Arc::new(ZNFusionRule::new(2).unwrap()),
        &rectangular_svd_tensor(3, 2),
    );
    let leases = Cell::new(0);
    let refused = factor::<symtn_core::MultiplicityFreeAdmissionMode, _, _, _, _>(
        engine,
        CountingLease(&leases),
        op::SvdVals,
        FactorSource::AdjointOf {
            parent: bound.as_ref().dynamic(),
        },
    );
    assert!(matches!(refused, Err(OperationError::Internal { .. })));
    assert_eq!(leases.get(), 0);
}

/// A spectrum or payload shorter than the bond or source region it is paired
/// with is refused in every build profile, never partly applied.
#[test]
fn seam_refuses_short_spectrum_and_short_payload() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let tensor = rectangular_svd_tensor(2, 2);
    let bound = bound_tensor(Arc::new(ZNFusionRule::new(2).unwrap()), &tensor);
    let space = bound.as_ref().dynamic().space().clone();
    let short = [SectorSpectrum {
        sector: SectorId::new(0),
        values: vec![2.0],
    }];
    let mut data = tensor.data().to_vec();
    assert!(matches!(
        crate::seam::scale_axis_by_spectrum_mapped(space.space(), &mut data, None, &short, |v| v),
        Err(OperationError::Internal { .. })
    ));
    let mut dst = vec![0.0; data.len()];
    assert!(matches!(
        crate::seam::axpby_axis_by_spectrum_into(
            space.space(),
            &mut dst,
            &data,
            None,
            &short,
            |v| v,
            1.0,
            0.0
        ),
        Err(OperationError::Internal { .. })
    ));
    assert!(matches!(
        crate::seam::diagonal_bond_data(space.space(), &short, &|v| v),
        Err(OperationError::Internal { .. })
    ));
    let bond = std::collections::BTreeMap::from([(SectorId::new(0), 2)]);
    assert!(matches!(
        crate::seam::rectangular_diagonal_bond_tensor::<_, _, f64>(
            &<symtn_core::MultiplicityFreeAdmissionMode as crate::seam::FactorMode<_>>::authority(
                &space
            ),
            &short,
            &bond,
            &bond,
        ),
        Err(OperationError::Internal { .. })
    ));

    let plan = crate::factorize::compact_factor_plan_for_test(&space).unwrap();
    let payload = &data[..3];
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    assert!(matches!(
        crate::seam::svd_compact_regions(engine, &mut dense, payload, &plan),
        Err(OperationError::ElementCountMismatch {
            expected: 4,
            actual: 3
        })
    ));
    assert!(matches!(
        crate::seam::eigh_full_regions(engine, &mut dense, payload, &plan),
        Err(OperationError::ElementCountMismatch {
            expected: 4,
            actual: 3
        })
    ));
}
