use super::*;
use crate::su2::{su2_irrep, su2_rule};
use symtn::sector::charge;

const VACUUM: u16 = 1;
const TAU: u16 = 2;

fn vacuum_object() -> TableObject {
    fib_object(VACUUM)
}

fn tau_object() -> TableObject {
    fib_object(TAU)
}

fn labels(sectors: &[TableObject]) -> Vec<u16> {
    sectors.iter().map(fib_label).collect()
}

/// A space's `Debug` names its rule and maps each sector label, not its
/// engine id, to its degeneracy, in stored order.
#[test]
fn space_debug_shows_labels() {
    let rule = Arc::new(symtn::sector::U1FusionRule);
    let charge = |q| symtn::sector::U1Irrep::new(q).unwrap();
    let space = GradedSpace::new(rule, [(charge(-1), 1), (charge(0), 2)]).unwrap();

    assert_eq!(
        format!("{space:?}"),
        "GradedSpace { rule: U1FusionRule, sectors: {U1Irrep { charge: 0 }: 2, \
         U1Irrep { charge: -1 }: 1}, dual: false }"
    );
}

#[test]
fn fibonacci_codec_reaches_public_graded_space_construction() {
    let _serial = crate::counting_alloc::serial();
    // What: the table provider's public labels cross the ordinary typed
    // codec boundary and return in engine-sector order. Tensor execution has a
    // separate complex-coefficient admission boundary and is not claimed here.
    let space =
        GradedSpace::new(table_fibonacci(), [(tau_object(), 3), (vacuum_object(), 2)]).unwrap();

    assert_eq!(
        space.sectors().unwrap(),
        vec![vacuum_object(), tau_object()]
    );
    assert_eq!(space.degeneracies(), &[2, 3]);
    assert!(!space.is_dual());
}

#[test]
fn fibonacci_complex_tensor_reaches_all_checked_constructors() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    let runtime = runtime();
    let space =
        GradedSpace::new(table_fibonacci(), [(vacuum_object(), 1), (tau_object(), 1)]).unwrap();

    let zeros: TensorMap<_, Complex64> =
        TensorMap::zeros(engine, &runtime, [&space], [&space]).unwrap();
    assert!(zeros
        .dense_data()
        .unwrap()
        .iter()
        .all(|&value| value == Complex64::new(0.0, 0.0)));

    let filled: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&space], [&space], |trees, indices| {
            Complex64::new(
                (indices.iter().sum::<usize>() + 1) as f64,
                if trees.coupled() == &tau_object() {
                    1.0
                } else {
                    -1.0
                },
            )
        })
        .unwrap();
    assert!(filled
        .dense_data()
        .unwrap()
        .iter()
        .any(|value| value.im != 0.0));

    let random: TensorMap<_, Complex64> =
        TensorMap::rand_with_seed(engine, &runtime, [&space], [&space], 0x9E37_79B9_7F4A_7C15)
            .unwrap();
    let seeded: TensorMap<_, Complex64> =
        TensorMap::rand_with_seed(engine, &runtime, [&space], [&space], 592_301).unwrap();
    assert_eq!(
        random.dense_data().unwrap().len(),
        zeros.dense_data().unwrap().len()
    );
    assert_eq!(
        seeded.dense_data().unwrap().len(),
        zeros.dense_data().unwrap().len()
    );
    assert!(seeded
        .dense_data()
        .unwrap()
        .iter()
        .any(|value| value.im != 0.0));
}

fn fibonacci_tau_braid_fixture(runtime: &Runtime) -> TensorMap<TableCategoryRule, Complex64> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let tau = GradedSpace::new(table_fibonacci(), [(tau_object(), 1)]).unwrap();
    TensorMap::from_subblock_fn(engine, runtime, [&tau, &tau, &tau], [&tau], |trees, _| {
        match labels(trees.codomain_innerlines()).as_slice() {
            [VACUUM] => Complex64::new(1.0, 0.0),
            [TAU] => Complex64::new(0.0, 0.0),
            inner => panic!("unexpected Fibonacci fusion path {inner:?}"),
        }
    })
    .unwrap()
}

fn fibonacci_tau_channel(tensor: &TensorMap<TableCategoryRule, Complex64>) -> [Complex64; 2] {
    let mut values = [Complex64::new(0.0, 0.0); 2];
    for (trees, block) in tensor.subblocks().unwrap() {
        if trees.coupled() != &tau_object() {
            continue;
        }
        let slot = match labels(trees.codomain_innerlines()).as_slice() {
            [VACUUM] => 0,
            [TAU] => 1,
            inner => panic!("unexpected Fibonacci fusion path {inner:?}"),
        };
        values[slot] = *block.get(&[0, 0, 0, 0]).unwrap();
    }
    values
}

#[test]
fn fibonacci_forward_braid_matches_closed_form_and_tensorkit_fixture() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // Isolated: the completed-transformer counters are process-global.
    if crate::typed_facade::run_isolated_or_return(
        "SYMTN_TYPED_FACADE_FIBONACCI_FORWARD_BRAID_MATCHES_CLOSED_F",
        "typed_facade::space::fibonacci_forward_braid_matches_closed_form_and_tensorkit_fixture",
    ) {
        return;
    }
    let runtime = runtime();
    let source = fibonacci_tau_braid_fixture(&runtime);
    symtn::cache::clear();
    let braided = source
        .braid(engine, &[0, 2, 1], &[3], &[0, 1, 2, 3])
        .unwrap();
    let cold = crate::typed_facade::completed_transformers();
    assert_eq!((cold.entries(), cold.misses(), cold.hits()), (1, 1, 0));
    let warm = source
        .braid(engine, &[0, 2, 1], &[3], &[0, 1, 2, 3])
        .unwrap();
    assert_eq!(warm.dense_data().unwrap(), braided.dense_data().unwrap());
    let warm_info = crate::typed_facade::completed_transformers();
    assert_eq!(
        (warm_info.entries(), warm_info.misses(), warm_info.hits()),
        (1, 1, 1)
    );
    let actual = fibonacci_tau_channel(&braided);

    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let f = [
        [1.0 / phi, 1.0 / phi.sqrt()],
        [1.0 / phi.sqrt(), -1.0 / phi],
    ];
    let r = [
        Complex64::from_polar(1.0, 4.0 * std::f64::consts::PI / 5.0),
        Complex64::from_polar(1.0, -3.0 * std::f64::consts::PI / 5.0),
    ];
    let expected = [
        f[0][0] * r[0] * f[0][0] + f[0][1] * r[1] * f[1][0],
        f[1][0] * r[0] * f[0][0] + f[1][1] * r[1] * f[1][0],
    ];
    for (value, oracle) in actual.into_iter().zip(expected) {
        assert!((value - oracle).norm() < 1e-12, "{value:?} != {oracle:?}");
    }

    // TensorKit 0.17 / TensorKitSectors Fibonacci, pinned independently from
    // `treebraider` on the same all-tau, total-tau basis and braid convention.
    let tensorkit = [
        Complex64::new(-0.5, -0.3632712640026805),
        Complex64::new(-0.2429341358783228, 0.7476743906106103),
    ];
    for (value, oracle) in fibonacci_tau_channel(&braided).into_iter().zip(tensorkit) {
        assert!((value - oracle).norm() < 1e-12, "{value:?} != {oracle:?}");
    }

    let back = braided
        .braid(engine, &[0, 2, 1], &[3], &[0, 2, 1, 3])
        .unwrap();
    for (value, oracle) in fibonacci_tau_channel(&back)
        .into_iter()
        .zip(fibonacci_tau_channel(&source))
    {
        assert!((value - oracle).norm() < 1e-12);
    }
}

#[test]
fn fibonacci_planar_transforms_roundtrip_without_braiding() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    let runtime = runtime();
    let source = fibonacci_tau_braid_fixture(&runtime);
    assert_eq!(
        source
            .codomain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false, false, false]
    );
    assert_eq!(
        source
            .domain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false]
    );

    let repartitioned = source.repartition(engine, 2).unwrap();
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    // Pinned TensorKit `repartition` fixture; the same value is the
    // independent rigidity oracle sqrt(d_tau).
    assert_data_close_c64(
        repartitioned.dense_data().unwrap(),
        &[Complex64::new(phi.sqrt(), 0.0), Complex64::new(0.0, 0.0)],
    );
    assert_eq!(
        (repartitioned.codomain_rank(), repartitioned.domain_rank()),
        (2, 2)
    );
    assert_eq!(
        repartitioned.codomain()[0].sectors().unwrap(),
        [tau_object()]
    );
    assert_eq!(repartitioned.domain()[1].sectors().unwrap(), [tau_object()]);
    assert_eq!(
        repartitioned
            .codomain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false, false]
    );
    assert_eq!(
        repartitioned
            .domain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false, true]
    );
    assert_data_close_c64(
        repartitioned
            .repartition(engine, 3)
            .unwrap()
            .dense_data()
            .unwrap(),
        source.dense_data().unwrap(),
    );

    let transposed = full_transpose!(engine, source).unwrap();
    // Pinned TensorKit planar-transpose fixture and the closed-form first row
    // of the Fibonacci F matrix.
    assert_data_close_c64(
        transposed.dense_data().unwrap(),
        &[
            Complex64::new(1.0 / phi, 0.0),
            Complex64::new(1.0 / phi.sqrt(), 0.0),
        ],
    );
    assert_eq!(
        (transposed.codomain_rank(), transposed.domain_rank()),
        (1, 3)
    );
    assert_eq!(
        transposed
            .codomain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [true]
    );
    assert_eq!(
        transposed
            .domain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [true, true, true]
    );
    assert_data_close_c64(
        full_transpose!(engine, transposed)
            .unwrap()
            .dense_data()
            .unwrap(),
        source.dense_data().unwrap(),
    );

    let explicit = source.transpose(engine, &[3], &[2, 1, 0]).unwrap();
    assert_data_close_c64(
        explicit.dense_data().unwrap(),
        transposed.dense_data().unwrap(),
    );
    for (trees, _) in explicit.subblocks().unwrap() {
        assert_eq!(trees.codomain_uncoupled(), &[tau_object()]);
        assert_eq!(trees.domain_uncoupled(), &[tau_object(); 3]);
    }
}

#[test]
fn fibonacci_otimes_matches_the_nontrivial_tensorkit_fixture() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    let runtime = runtime();
    let tau = GradedSpace::new(table_fibonacci(), [(tau_object(), 1)]).unwrap();
    let dual_tau = tau.dual().unwrap();
    let alpha = Complex64::new(2.0, 3.0);
    let beta = Complex64::new(-1.0, 2.0);
    let gamma = alpha * beta;
    assert_eq!(gamma, Complex64::new(-8.0, 1.0));

    let lhs: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&tau], [&tau], |_, _| alpha).unwrap();
    let rhs: TensorMap<_, Complex64> = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&dual_tau, &tau],
        [&dual_tau, &tau],
        |trees, _| {
            if trees.coupled() == &tau_object() {
                beta
            } else {
                Complex64::new(0.0, 0.0)
            }
        },
    )
    .unwrap();
    let product = lhs.otimes(engine, &rhs).unwrap();

    assert_eq!(
        product
            .codomain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false, true, false]
    );
    assert_eq!(
        product
            .domain()
            .iter()
            .map(GradedSpace::is_dual)
            .collect::<Vec<_>>(),
        [false, true, false]
    );

    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let tau_oracle = [
        [1.0 / phi, -1.0 / (phi * phi.sqrt())],
        [-1.0 / (phi * phi.sqrt()), 1.0 / phi.powi(2)],
    ];
    let mut seen = [[false; 2]; 2];
    let mut vacuum = 0;
    for (trees, block) in product.subblocks().unwrap() {
        let value = *block.get(&[0; 6]).unwrap();
        if trees.coupled() == &vacuum_object() {
            vacuum += 1;
            assert_data_close_c64(&[value], &[gamma]);
            continue;
        }
        let slot = |innerlines: &[TableObject]| match labels(innerlines).as_slice() {
            [VACUUM] => 0,
            [TAU] => 1,
            innerlines => panic!("unexpected Fibonacci innerlines {innerlines:?}"),
        };
        let (row, column) = (
            slot(trees.codomain_innerlines()),
            slot(trees.domain_innerlines()),
        );
        seen[row][column] = true;
        assert_data_close_c64(&[value], &[gamma * tau_oracle[row][column]]);
    }
    assert_eq!(vacuum, 1);
    assert_eq!(seen, [[true; 2]; 2]);
}

fn fibonacci_matrix_entry(seed: f64, sector: &TableObject, row: usize, column: usize) -> Complex64 {
    let channel = match fib_label(sector) {
        VACUUM => 0.0,
        TAU => 7.0,
        other => panic!("not a Fibonacci sector: {other:?}"),
    };
    Complex64::new(
        seed + channel + 2.0 * row as f64 - column as f64,
        0.5 * seed - channel + row as f64 + 3.0 * column as f64,
    )
}

#[test]
fn fibonacci_compose_is_complex_coupled_sector_matrix_multiplication() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // Isolated: the completed-transformer counters are process-global.
    if crate::typed_facade::run_isolated_or_return(
        "SYMTN_TYPED_FACADE_FIBONACCI_COMPOSE_IS_COMPLEX_COUPLED_SEC",
        "typed_facade::space::fibonacci_compose_is_complex_coupled_sector_matrix_multiplication",
    ) {
        return;
    }
    // What: fixed-boundary Fibonacci composition multiplies every coupled
    // sector block, preserves left authority, and is identical cold and warm,
    // the warm call replaying the route the cold one kept.
    let _guard = cache_lock();
    let runtime = runtime();
    let provider = Arc::new(table_fibonacci());
    let rows = GradedSpace::new(
        Arc::clone(&provider),
        [(vacuum_object(), 1), (tau_object(), 2)],
    )
    .unwrap();
    let shared = GradedSpace::new(
        Arc::clone(&provider),
        [(vacuum_object(), 2), (tau_object(), 3)],
    )
    .unwrap();
    let columns = GradedSpace::new(
        Arc::clone(&provider),
        [(vacuum_object(), 2), (tau_object(), 1)],
    )
    .unwrap();
    let lhs: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&shared], |trees, indices| {
            fibonacci_matrix_entry(1.0, trees.coupled(), indices[0], indices[1])
        })
        .unwrap();
    let rhs: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&shared], [&columns], |trees, indices| {
            fibonacci_matrix_entry(5.0, trees.coupled(), indices[0], indices[1])
        })
        .unwrap();
    symtn::cache::clear();
    let before = crate::typed_facade::completed_transformers();
    let cold = lhs.compose(engine, &rhs).unwrap();
    let after_cold = crate::typed_facade::completed_transformers();
    let warm = lhs.compose(engine, &rhs).unwrap();
    let expected: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&columns], |trees, indices| {
            let inner = match fib_label(trees.coupled()) {
                VACUUM => 2,
                TAU => 3,
                other => panic!("not a Fibonacci sector: {other:?}"),
            };
            (0..inner)
                .map(|k| {
                    fibonacci_matrix_entry(1.0, trees.coupled(), indices[0], k)
                        * fibonacci_matrix_entry(5.0, trees.coupled(), k, indices[1])
                })
                .sum()
        })
        .unwrap();

    assert_data_close_c64(cold.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_data_close_c64(warm.dense_data().unwrap(), expected.dense_data().unwrap());
    assert!(std::ptr::eq(cold.provider(), lhs.provider()));
    // The cold composition keeps its resolved route; the warm one answers
    // from it and adds nothing.
    assert_eq!(after_cold.admissions(), before.admissions() + 1);
    let after_warm = crate::typed_facade::completed_transformers();
    assert_eq!(
        (after_warm.admissions(), after_warm.hits()),
        (after_cold.admissions(), after_cold.hits() + 1)
    );

    // What: the same genuinely complex blocks are associative, while ordinary
    // contraction refuses even this crossing-free boundary.
    let mut matrix = |seed| {
        TensorMap::from_subblock_fn(engine, &runtime, [&shared], [&shared], |trees, indices| {
            fibonacci_matrix_entry(seed, trees.coupled(), indices[0], indices[1])
        })
        .unwrap()
    };
    let (a, b, c): (_, _, TensorMap<_, Complex64>) = (matrix(1.0), matrix(3.0), matrix(8.0));

    let left = a.compose(engine, &b).unwrap().compose(engine, &c).unwrap();
    let b_compose = &b.compose(engine, &c).unwrap();
    let right = a.compose(engine, b_compose).unwrap();
    assert_data_close_c64(left.dense_data().unwrap(), right.dense_data().unwrap());

    symtn::cache::clear();
    let before = crate::typed_facade::completed_transformers();
    let error = a
        .contract(
            engine,
            &b,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        symtn::typed::Error::Operation(operation)
            if matches!(*operation, symtn::typed::OperationError::UnsupportedContractionBraiding { operation: symtn::typed::BraidingOp::Contraction, .. })
    ));
    assert_eq!(crate::typed_facade::completed_transformers(), before);

    let other_runtime = Runtime::new();
    let other: TensorMap<_, Complex64> = TensorMap::from_subblock_fn(
        engine,
        &other_runtime,
        [&shared],
        [&shared],
        |trees, indices| fibonacci_matrix_entry(2.0, trees.coupled(), indices[0], indices[1]),
    )
    .unwrap();
    assert!(matches!(
        a.compose(engine, &other).unwrap_err(),
        symtn::typed::Error::RuntimeMismatch
    ));
    assert!(matches!(
        a.contract(
            engine,
            &other,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1]
            }
        )
        .unwrap_err(),
        symtn::typed::Error::RuntimeMismatch
    ));
}

#[test]
fn fibonacci_ordinary_permute_rejection_does_not_publish_a_cache_entry() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    // Isolated: the completed-transformer counters are process-global.
    if crate::typed_facade::run_isolated_or_return(
        "SYMTN_TYPED_FACADE_FIBONACCI_ORDINARY_PERMUTE_REJECTION_DOE",
        "typed_facade::space::fibonacci_ordinary_permute_rejection_does_not_publish_a_cache_entry",
    ) {
        return;
    }
    let runtime = runtime();
    let source = fibonacci_tau_braid_fixture(&runtime);
    symtn::cache::clear();
    let before = crate::typed_facade::completed_transformers();
    let error = source.permute(engine, &[0, 2, 1], &[3]).unwrap_err();
    assert!(
        matches!(
            crate::report::cause::<symtn::typed::OperationError>(&error),
            Some(symtn::typed::OperationError::UnsupportedBraidingStyle { .. })
        ),
        "{error:?}"
    );
    assert_eq!(crate::typed_facade::completed_transformers(), before);
}

#[test]
fn graded_space_drops_zero_degeneracy_sectors() {
    let _serial = crate::counting_alloc::serial();
    // What: the leg invariant (a zero-degeneracy sector is absent) reaches the
    // typed surface unchanged.
    let provider = Arc::new(external_z3());
    let space = GradedSpace::new(provider, [(Z3Charge(0), 2), (Z3Charge(1), 0)]).unwrap();

    assert_eq!(space.sectors().unwrap(), vec![Z3Charge(0)]);
    assert_eq!(space.degeneracies(), &[2]);
}

#[test]
fn graded_space_constructor_queries_and_algebra_match_tensorkit() {
    let _serial = crate::counting_alloc::serial();
    fn generic_dim<R>(space: &GradedSpace<R>) -> f64
    where
        R: symtn::sector::TypedSectorAdmission,
        R::Mode: symtn::typed::TypedSpaceModeDispatch<R>,
    {
        space.dim().ok().unwrap()
    }

    let ordinary = GradedSpace::<symtn::sector::U1FusionRule>::new(
        symtn::sector::U1FusionRule,
        [(symtn::sector::U1Irrep::new(0).unwrap(), 1)],
    )
    .unwrap();
    assert_eq!(
        ordinary.sectors().unwrap(),
        [symtn::sector::U1Irrep::new(0).unwrap()]
    );

    let provider = Arc::new(symtn::sector::U1FusionRule);
    let shared = GradedSpace::new(
        Arc::clone(&provider),
        [(symtn::sector::U1Irrep::new(0).unwrap(), 1)],
    )
    .unwrap();
    assert!(std::ptr::eq(shared.provider(), provider.as_ref()));
    assert_eq!(shared.sectors().unwrap(), ordinary.sectors().unwrap());
    assert_eq!(shared.degeneracies(), ordinary.degeneracies());
    assert_eq!(shared.is_dual(), ordinary.is_dual());
    let dual = GradedSpace::new(
        Arc::clone(&provider),
        [(symtn::sector::U1Irrep::new(1).unwrap(), 2)],
    )
    .and_then(|space| space.dual())
    .unwrap();
    assert!(std::ptr::eq(dual.provider(), provider.as_ref()));
    assert_eq!(
        dual.sectors().unwrap(),
        [symtn::sector::U1Irrep::new(-1).unwrap()]
    );
    assert_eq!(
        dual.degeneracy(symtn::sector::U1Irrep::new(-1).unwrap())
            .unwrap(),
        2
    );
    assert_eq!(
        dual.degeneracy(symtn::sector::U1Irrep::new(1).unwrap())
            .unwrap(),
        0
    );
    let back = dual.dual().unwrap();
    assert!(!back.is_dual());
    assert_eq!(
        back.sectors().unwrap(),
        [symtn::sector::U1Irrep::new(1).unwrap()]
    );
    assert_eq!(
        back.dual().unwrap().sectors().unwrap(),
        dual.sectors().unwrap()
    );

    let unit = dual.unitspace().unwrap();
    assert!(std::ptr::eq(unit.provider(), provider.as_ref()));
    assert!(!unit.is_dual());
    assert_eq!(
        unit.sectors().unwrap(),
        [symtn::sector::U1Irrep::new(0).unwrap()]
    );
    assert_eq!(unit.degeneracies(), [1]);

    let left = GradedSpace::new(
        Arc::clone(&provider),
        [
            (symtn::sector::U1Irrep::new(0).unwrap(), 1),
            (symtn::sector::U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let right = GradedSpace::new(
        Arc::clone(&provider),
        [(symtn::sector::U1Irrep::new(-1).unwrap(), 3)],
    )
    .unwrap();
    let fused = left.fuse(&right).unwrap();
    assert_eq!(
        fused
            .degeneracy(symtn::sector::U1Irrep::new(-1).unwrap())
            .unwrap(),
        3
    );
    assert_eq!(
        fused
            .degeneracy(symtn::sector::U1Irrep::new(0).unwrap())
            .unwrap(),
        6
    );
    assert!(!fused.is_dual());
    assert_eq!(generic_dim(&left), 3.0);

    let summed = left.oplus(&right).unwrap();
    assert_eq!(
        summed
            .degeneracy(symtn::sector::U1Irrep::new(-1).unwrap())
            .unwrap(),
        3
    );
    assert_eq!(
        summed
            .degeneracy(symtn::sector::U1Irrep::new(0).unwrap())
            .unwrap(),
        1
    );
    assert_eq!(
        summed
            .degeneracy(symtn::sector::U1Irrep::new(1).unwrap())
            .unwrap(),
        2
    );
    assert!(left
        .oplus(&right.dual().unwrap())
        .err()
        .unwrap()
        .report()
        .contains("opposite duality"));
    let huge = GradedSpace::new(
        Arc::clone(&provider),
        [(symtn::sector::U1Irrep::new(0).unwrap(), usize::MAX)],
    )
    .unwrap();
    assert!(huge
        .oplus(&ordinary)
        .err()
        .unwrap()
        .report()
        .contains("oplus: degeneracy overflow"));
    assert!(huge
        .fuse(&left)
        .err()
        .unwrap()
        .report()
        .contains("fuse: degeneracy overflow"));

    let su2_provider = Arc::new(su2_rule());
    let half = su2_irrep(1);
    let su2_left = GradedSpace::new(Arc::clone(&su2_provider), [(half.clone(), 2)])
        .and_then(|space| space.dual())
        .unwrap();
    let su2_right = GradedSpace::new(Arc::clone(&su2_provider), [(half.clone(), 3)]).unwrap();
    assert_eq!(su2_left.sectors().unwrap(), [half]);
    assert!(su2_left.is_dual());
    assert_eq!(su2_left.dim().unwrap(), 4.0);
    let su2_fused = su2_left.fuse(&su2_right).unwrap();
    assert_eq!(su2_fused.degeneracy(&su2_irrep(0)).unwrap(), 6);
    assert_eq!(su2_fused.degeneracy(&su2_irrep(2)).unwrap(), 6);

    let z2_provider = Arc::new(symtn::sector::ZNFusionRule::new(2).unwrap());
    let z2_dual = GradedSpace::new(
        z2_provider,
        [(symtn::sector::ZNIrrep::new(1, 2).unwrap(), 1)],
    )
    .and_then(|space| space.dual())
    .unwrap();
    assert_eq!(
        z2_dual.sectors().unwrap(),
        [symtn::sector::ZNIrrep::new(1, 2).unwrap()]
    );
    assert!(z2_dual.is_dual());

    let product_provider = Arc::new(
        symtn_sectors::ProductFusionRule::new(
            symtn::sector::U1FusionRule,
            symtn::sector::FermionParityFusionRule,
        )
        .unwrap(),
    );
    let product_left = GradedSpace::new(
        Arc::clone(&product_provider),
        [(
            symtn::sector::ProductSector::new(
                symtn::sector::U1Irrep::new(1).unwrap(),
                symtn::sector::FermionParityIrrep::ODD,
            ),
            2,
        )],
    )
    .unwrap();
    let product_right = GradedSpace::new(
        product_provider,
        [(
            symtn::sector::ProductSector::new(
                symtn::sector::U1Irrep::new(-1).unwrap(),
                symtn::sector::FermionParityIrrep::ODD,
            ),
            3,
        )],
    )
    .unwrap();
    let product_fused = product_left.fuse(&product_right).unwrap();
    assert_eq!(
        product_fused
            .degeneracy(symtn::sector::ProductSector::new(
                symtn::sector::U1Irrep::new(0).unwrap(),
                symtn::sector::FermionParityIrrep::EVEN,
            ))
            .unwrap(),
        6
    );
}

#[test]
fn graded_space_rejects_a_duplicate_label_by_name() {
    let _serial = crate::counting_alloc::serial();
    // What: the duplicate is reported as the caller's own label, which needs
    // the check to run before the label is encoded away into a `SectorId`.
    let provider = Arc::new(external_z3());
    let error = GradedSpace::new(provider, [(Z3Charge(1), 2), (Z3Charge(1), 3)]).unwrap_err();

    let message = error.to_string();
    assert!(message.contains("Z3Charge(1)"), "{message}");
    assert!(message.contains("more than once"), "{message}");
}

#[test]
fn graded_space_reports_aliased_labels_as_a_codec_law_violation() {
    let _serial = crate::counting_alloc::serial();
    // What: two distinct labels encoding to one id is the provider breaking
    // codec injectivity, not the caller declaring a sector twice, and the two
    // cases must not be conflated in the diagnosis.
    let provider = Arc::new(external_z3_with(Quirk::AliasLabels));
    let error = GradedSpace::new(provider, [(Z3Charge(0), 2), (Z3Charge(1), 3)]).unwrap_err();

    let message = error.to_string();
    assert!(message.contains("SectorCodec"), "{message}");
    assert!(message.contains("Z3Charge(0)"), "{message}");
    assert!(message.contains("Z3Charge(1)"), "{message}");
}

#[test]
fn graded_space_reports_an_unrepresentable_label() {
    let _serial = crate::counting_alloc::serial();
    // What: an out-of-domain label surfaces the provider's own encode error.
    let provider = Arc::new(external_z3());
    let error = GradedSpace::new(provider, [(Z3Charge(7), 2)]).unwrap_err();

    assert!(error.report().contains("Z3 charge 7"), "{error}");
    let provider = Arc::new(external_z3());
    let space = z3_leg(&provider, false);
    assert!(matches!(
        space.degeneracy(Z3Charge(7)),
        Err(symtn::typed::Error::FusionAlgebra(error))
            if matches!(*error, FusionAlgebraError::UnrepresentableSectorLabel { .. })
    ));
}

#[test]
fn graded_space_dual_flips_the_leg_and_dualizes_non_self_dual_labels() {
    let _serial = crate::counting_alloc::serial();
    // What: `dual` uses the provider's checked dual, so Z3's charge 1 and
    // charge 2 swap (with their degeneracies) and the dual flag flips.
    let provider = Arc::new(external_z3());
    let space = z3_leg(&provider, false);
    let dual = space.dual().unwrap();

    assert!(dual.is_dual());
    assert_eq!(
        dual.sectors().unwrap(),
        vec![Z3Charge(0), Z3Charge(1), Z3Charge(2)]
    );
    // Charge 1 (degeneracy 3) became charge 2 and vice versa.
    assert_eq!(dual.degeneracies(), &[2, 1, 3]);
    assert_eq!(dual.dual().unwrap().degeneracies(), space.degeneracies());
}

#[test]
fn graded_space_dual_surfaces_a_failing_checked_dual() {
    let _serial = crate::counting_alloc::serial();
    // What: a provider that cannot dual a sector reports its own typed error
    // rather than producing a partially dualized leg.
    let provider = Arc::new(external_z3_with(Quirk::FailDual));
    let space = z3_leg(&provider, false);

    assert!(matches!(
        space.dual(),
        Err(symtn::typed::Error::FusionAlgebra(error))
            if matches!(*error, FusionAlgebraError::InvalidSector { .. })
    ));
}

#[test]
fn graded_space_dual_reports_a_non_injective_dual_instead_of_panicking() {
    let _serial = crate::counting_alloc::serial();
    // What: a provider whose dual collapses two sectors onto one id is a
    // broken rigidity structure. The leg cannot hold the result, and the
    // failure must come back as a typed error, not a panic inside this
    // `Result`-returning API.
    let provider = Arc::new(external_z3_with(Quirk::CollapsingDual));
    let space = z3_leg(&provider, false);

    let error = space.dual().unwrap_err();

    assert!(error.to_string().contains("not injective"), "{error}");
    assert!(
        GradedSpace::new(provider, [(Z3Charge(0), 1), (Z3Charge(1), 1)])
            .and_then(|space| space.dual())
            .err()
            .unwrap()
            .report()
            .contains("not injective")
    );
}

#[test]
fn graded_space_carries_a_simple_fusion_provider_too() {
    let _serial = crate::counting_alloc::serial();
    // Isolated: the completed-transformer counters are process-global.
    if crate::typed_facade::run_isolated_or_return(
        "SYMTN_TYPED_FACADE_GRADED_SPACE_CARRIES_A_SIMPLE_FUSION_PRO",
        "typed_facade::space::graded_space_carries_a_simple_fusion_provider_too",
    ) {
        return;
    }
    symtn::cache::clear();
    // What: nothing in the typed space is abelian-specific.
    let provider = Arc::new(external_su2());
    let space = su2_leg(&provider, true);

    assert_eq!(space.sectors().unwrap(), vec![su2_irrep(1)]);
    assert!(space.is_dual());
    assert_eq!(crate::typed_facade::completed_transformers().entries(), 0);
}

// ---------------------------------------------------------------------------
// `TensorMap<R, D>` ownership and `zeros`.
// ---------------------------------------------------------------------------

#[test]
fn graded_space_reports_labels_in_provider_sector_id_order() {
    let _serial = crate::counting_alloc::serial();
    // What: `sectors()` decodes back to the caller's labels, ordered by the
    // provider's sector id (not by label order), with degeneracies parallel.
    let provider = Arc::new(external_z3());
    let space = GradedSpace::new(
        Arc::clone(&provider),
        [(Z3Charge(2), 1), (Z3Charge(0), 2), (Z3Charge(1), 3)],
    )
    .unwrap();

    assert_eq!(
        space.sectors().unwrap(),
        vec![Z3Charge(0), Z3Charge(1), Z3Charge(2)]
    );
    assert_eq!(space.degeneracies(), &[2, 3, 1]);
    assert!(!space.is_dual());
}

/// What: a plain U(1) charge reaches every label entry through the rule,
/// next to the typed label it names.
#[test]
fn plain_labels_reach_every_label_entry() {
    use symtn::sector::{charge, U1FusionRule};
    use symtn::typed::{CpuEngine, LegSelection};

    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(-1), 3)]).unwrap();
    assert_eq!(v.degeneracy(charge(-1)).unwrap(), 3);
    assert_eq!(v.degeneracy(charge(0)).unwrap(), 2);
    assert_eq!(v.degeneracy(charge(5)).unwrap(), 0);

    let selection = LegSelection::new(&v, [(charge(-1), [0, 2])]).unwrap();
    assert_eq!(selection.positions(charge(-1)).unwrap(), [0, 2]);
    assert_eq!(selection.positions(charge(0)).unwrap(), Vec::<usize>::new());

    let d = TensorMap::<_, f64>::diagonal(
        engine,
        &runtime(),
        &v,
        [
            (charge(0), vec![1.0, 2.0]),
            (charge(-1), vec![3.0, 4.0, 5.0]),
        ],
    )
    .unwrap();
    let block = d.block(charge(-1)).unwrap();
    assert_eq!((block.rows(), block.cols()), (3, 3));
}

/// What: a value the rule rejects fails at the entry's own `?` with the
/// rule's label error, which names the value.
#[test]
fn rejected_plain_label_is_the_rule_error() {
    use symtn::sector::U1FusionRule;

    let rejected = |result: Result<_, symtn::typed::Error>| match result {
        Err(symtn::typed::Error::FusionAlgebra(error)) => match *error {
            FusionAlgebraError::UnrepresentableSectorLabel { label, .. } => label,
            other => panic!("expected UnrepresentableSectorLabel, got {other:?}"),
        },
        other => panic!("expected a label error, got {other:?}"),
    };
    assert_eq!(
        rejected(GradedSpace::new(U1FusionRule, [(charge(i32::MIN.into()), 1)]).map(|_| ())),
        "-2147483648"
    );
    let v = GradedSpace::new(U1FusionRule, [(charge(0), 1)]).unwrap();
    assert_eq!(
        rejected(v.degeneracy(charge(i32::MIN.into())).map(|_| ())),
        "-2147483648"
    );
}
