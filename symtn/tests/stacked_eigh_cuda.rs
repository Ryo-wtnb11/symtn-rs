//! Device gates of `StackedTensorMap::eigh_full` and `StackedTensorMap::diagview`.
//!
//! CUDA transfer counters are thread-local, so these tests run concurrently.
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration stacked_eigh_cuda:: -- --ignored`.
//!
//! The device applies eager's largest-entry gauge, but with `B > 1` the
//! batched solver may differ from eager's in the last ULPs and a degenerate
//! eigenbasis is backend-dependent, so eigenvectors are checked through
//! gauge-invariant quantities: real members against device
//! eager, the Host eager decomposition and the Jacobi oracle, complex members
//! against a hand-made `U diag(λ) Uᴴ` and the Host stack.

#![cfg(feature = "cuda")]

use crate::common;
use crate::su2::{su2_irrep, su2_rule};

use crate::prepared;

use std::collections::BTreeSet;
use std::fmt::Debug;
use symtn::HermitianTol;

use num_complex::{Complex32, Complex64};
use symtn::error::{BatchError, MemberFault};
use symtn::expert::cuda_transfer_stats;
use symtn::{Eigh, GradedSpace, StackedTensorMap, TensorMap};
use symtn_dense::cost::CudaSmallFactorCosts;

use crate::prepared_complex_eigh::{
    check_spectral, complex_hermitian_members, spectral_members, spectral_reference,
    ComplexPayload, SectorOracle,
};
use common::DeviceRule;
use prepared::eigh::{
    check_member, degenerate_entry, has_degenerate_group, has_plus_minus_tie, hermitian_members,
    plus_minus_entry, sector_matrices, single_leg,
};
use prepared::{fz2u1_legs, members, su2_legs, u1_legs};

use crate::fixtures;

use fixtures::{codomain_axes, delta, domain_axes};

/// Checks every member of one device call against device eager within
/// `eigh_full`'s contract, and against Host eager through the oracle.
fn check_device_batch<R>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    label: &str,
    inputs: &[TensorMap<R, f64>],
) where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Debug,
{
    let device: Vec<_> = inputs.iter().map(|t| t.place(cuda).unwrap()).collect();
    let stack = StackedTensorMap::pack(inputs).unwrap().place(cuda).unwrap();
    let output = stack
        .eigh_full(
            cuda,
            &codomain_axes(&inputs[0]),
            &domain_axes(&inputs[0]),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let spectra = output.d.diagview(cuda).unwrap();
    let d_stack = output.d.place(&mut symtn::CpuEngine::serial()).unwrap();
    let v_stack = output.v.place(&mut symtn::CpuEngine::serial()).unwrap();
    for (member, (input, device_input)) in inputs.iter().zip(&device).enumerate() {
        let what = format!("{label} member {member}/{}", inputs.len());
        let Eigh {
            d: eager_d,
            v: eager_v,
        } = device_input
            .eigh_full(
                cuda,
                &codomain_axes(device_input),
                &domain_axes(device_input),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        let (eager_d, eager_v) = (
            eager_d.place(&mut symtn::CpuEngine::serial()).unwrap(),
            eager_v.place(&mut symtn::CpuEngine::serial()).unwrap(),
        );
        let d = d_stack.member(engine, member).unwrap();
        let v = v_stack.member(engine, member).unwrap();
        assert!(
            d.structure_signature() == eager_d.structure_signature(),
            "{what}: d space"
        );
        assert!(
            v.structure_signature() == eager_v.structure_signature(),
            "{what}: v space"
        );
        let diagonal = d.diagview(engine).unwrap();
        assert_eq!(spectra.len(), diagonal.len(), "{what}: sectors");
        for (got, want) in spectra.iter().zip(&diagonal) {
            let n = want.values.len();
            assert!(got.sector == want.sector, "{what}: sector order");
            assert_eq!(got.values.len(), n * inputs.len(), "{what}: length");
            assert!(
                got.values[member * n..][..n] == want.values,
                "{what}: values"
            );
        }
        check_member(&what, input, &d, &v, (&eager_d, &eager_v), f64::EPSILON);
        let Eigh {
            d: host_d,
            v: host_v,
        } = input
            .eigh_full(
                engine,
                &codomain_axes(input),
                &domain_axes(input),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        check_member(
            &format!("{what} vs Host"),
            input,
            &d,
            &v,
            (&host_d, &host_v),
            f64::EPSILON,
        );
    }
}

fn equivalence<R>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    label: &str,
    leg: GradedSpace<R>,
) where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Debug,
{
    for count in [1, 2, 17] {
        let inputs = hermitian_members(&[&leg, &leg], count, 3);
        assert!(inputs[0].subblock_count() > 3, "{label}: several blocks");
        check_device_batch(engine, cuda, &format!("{label} B={count}"), &inputs);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_members_equal_device_eager_and_the_oracle() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    equivalence(engine, cuda, "u1", u1_legs().0);
    equivalence(engine, cuda, "su2", su2_legs().0);
    equivalence(engine, cuda, "fz2u1", fz2u1_legs().0);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn plus_minus_lambda_and_degenerate_groups_compare_by_value() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    let leg = u1_legs().0;
    let j = su2_irrep;
    let su2 = GradedSpace::new(su2_rule(), [(j(0), 3), (j(1), 4)]).unwrap();
    for count in [1, 17] {
        let pm = single_leg(&leg, count, plus_minus_entry);
        assert!(has_plus_minus_tie(
            &pm[0]
                .eigh_full(
                    engine,
                    &codomain_axes(&pm[0]),
                    &domain_axes(&pm[0]),
                    HermitianTol::DEFAULT
                )
                .unwrap()
                .d
        ));
        check_device_batch(engine, cuda, &format!("u1 ±λ B={count}"), &pm);
        let degenerate = single_leg(&su2, count, degenerate_entry);
        assert!(has_degenerate_group(
            &degenerate[0]
                .eigh_full(
                    engine,
                    &codomain_axes(&degenerate[0]),
                    &domain_axes(&degenerate[0]),
                    HermitianTol::DEFAULT
                )
                .unwrap()
                .d
        ));
        check_device_batch(
            engine,
            cuda,
            &format!("su2 degenerate B={count}"),
            &degenerate,
        );
    }
}

/// A sector too large for one thread block, in `f64`, between two that fit, so
/// with every fitting block in the kernel one call mixes both routes.
fn mixed_route_leg() -> GradedSpace<symtn::sector::U1FusionRule> {
    crate::legs::u1_leg(&[(0, 2), (1, 130), (2, 5)])
}

/// A CUDA engine whose factorizations split their blocks with `costs`.
fn cuda_engine_on(costs: CudaSmallFactorCosts) -> symtn::CudaEngine {
    let mut cuda = crate::common::cuda_engine();
    symtn_dense::set_cuda_small_factor_costs(&mut cuda, Some(costs));
    cuda
}

/// Per call, whatever `B`: for each coupled sector the provider solves, one
/// solver call, one gauge launch and two copies (values and eigenvectors),
/// and for them together one spectra download and one upload of the ordered
/// values; for the kernel's sectors together, one launch, one table upload
/// and one status download; and the admission's upload and download. A cold
/// engine transfers as a warm one, and `d` is never uploaded dense. Reading
/// the eigenvalues afterwards is one more download.
#[test]
#[ignore = "requires a real CUDA device"]
fn submissions_and_transfers_do_not_depend_on_b() {
    submissions_do_not_depend_on_b(&[&su2_legs().0, &su2_legs().0], false);
    submissions_do_not_depend_on_b(&[&mixed_route_leg()], true);
}

/// `mixed`: the kernel takes all blocks but [`mixed_route_leg`]'s one over
/// the cap; otherwise the provider solves every block.
fn submissions_do_not_depend_on_b<R>(legs: &[&GradedSpace<R>], mixed: bool)
where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Debug,
{
    let engine = &mut symtn::CpuEngine::serial();
    let costs = if mixed {
        CudaSmallFactorCosts::ALL_KERNEL
    } else {
        CudaSmallFactorCosts::ALL_PER_BLOCK
    };
    let mut per_b = BTreeSet::new();
    for count in [1, 2, 17] {
        let cuda = &mut cuda_engine_on(costs);
        let inputs = hermitian_members(legs, count, 7);
        let (rows, cols) = (codomain_axes(&inputs[0]), domain_axes(&inputs[0]));
        let sizes: Vec<usize> = sector_matrices(&inputs[0])
            .values()
            .map(|m| m.rows)
            .collect();
        let provider = if mixed { 1 } else { sizes.len() as u64 };
        let kernel = u64::from(mixed);
        let sum_n: usize = sizes.iter().sum();
        let stack = StackedTensorMap::pack(&inputs)
            .unwrap()
            .place(cuda)
            .unwrap();
        let mut measured = || {
            let before = cuda_transfer_stats();
            let output = stack
                .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap();
            let eigh = delta(cuda_transfer_stats(), before);
            let before = cuda_transfer_stats();
            output.d.diagview(cuda).unwrap();
            let view = delta(cuda_transfer_stats(), before);
            (output, eigh, view)
        };
        let (_, cold, _) = measured();
        let (output, warm, view) = measured();
        assert_eq!(
            (cold.h2d_calls, cold.d2h_calls, cold.device_allocs),
            (warm.h2d_calls, warm.d2h_calls, warm.device_allocs),
            "B={count}: cold and warm"
        );
        // Every member's eigenvectors carry the gauge, so the stacked gauge
        // reads each member at its own offset: the first largest-|v| entry
        // of each column is non-negative (exact, a sign flip).
        let v_stack = output.v.place(&mut symtn::CpuEngine::serial()).unwrap();
        for member in 0..count {
            let v = v_stack.member(engine, member).unwrap();
            for (sector, matrix) in sector_matrices(&v) {
                for (j, column) in matrix.data.chunks(matrix.rows).enumerate() {
                    let pivot = column
                        .iter()
                        .copied()
                        .reduce(|best, x| if best.abs() < x.abs() { x } else { best })
                        .unwrap();
                    assert!(
                        pivot >= 0.0,
                        "B={count} member {member} {sector} column {j}: pivot {pivot}"
                    );
                }
            }
        }
        assert_eq!(
            (
                (
                    warm.small_factor_launches,
                    warm.solver_calls,
                    warm.gauge_ops
                ),
                (warm.copy_calls, warm.gemm_calls),
                (warm.h2d_calls, warm.d2h_calls),
            ),
            (
                (kernel, provider, provider),
                (2 * provider, 0),
                (2 + kernel, 2 + kernel),
            ),
            "B={count}"
        );
        // The ordered eigenvalues, the admission's table (`5 + 3J` words) and
        // the kernel's (`4 + 10J`), one job per member and sector.
        let values = count * sum_n * std::mem::size_of::<f64>();
        let words = 9 + 13 * sizes.len() * count;
        assert!(
            warm.h2d_bytes as usize <= values + words * std::mem::size_of::<i64>(),
            "B={count}: H2D {} bytes",
            warm.h2d_bytes
        );
        assert_eq!(
            (view.move_launches, view.d2h_calls, view.d2h_bytes as usize),
            (1, 1, values),
            "B={count}: diagview"
        );
        per_b.insert((
            (warm.h2d_calls, warm.device_allocs),
            (view.h2d_calls, view.device_allocs),
        ));
    }
    assert_eq!(
        per_b.len(),
        1,
        "per-call counts independent of B: {per_b:?}"
    );
}

/// One call whose small blocks the kernel solves and whose other block the
/// provider: every member is still that of eager and of the oracles, for a
/// real and a complex payload.
#[test]
#[ignore = "requires a real CUDA device"]
fn members_solved_on_both_routes_in_one_call_equal_eager_and_the_oracle() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut cuda_engine_on(CudaSmallFactorCosts::ALL_KERNEL);
    let leg = mixed_route_leg();
    check_device_batch(engine, cuda, "mixed", &hermitian_members(&[&leg], 3, 2));
    let (inputs, oracles) = spectral_members::<_, Complex64>(&leg, 3, 2);
    check_complex_device_batch(engine, cuda, "mixed", &inputs, Some(&oracles));
}

fn rejected<T>(result: Result<T, BatchError>) -> Vec<(usize, MemberFault)> {
    match result {
        Ok(_) => Vec::new(),
        Err(BatchError::MemberRejected { members }) => members,
        Err(other) => panic!("unexpected batch error {other:?}"),
    }
}

/// Non-Hermitian members are all named, the solver never launches, and
/// admission downloads once whatever `B` is.
#[test]
#[ignore = "requires a real CUDA device"]
fn non_hermitian_members_are_named_before_any_solver_launch() {
    let cuda = &mut crate::common::cuda_engine();
    let (leg, _) = u1_legs();
    for count in [3, 17] {
        let mut inputs = hermitian_members(&[&leg, &leg], count, 1);
        let x = members::<_, f64>(&[&leg, &leg], &[&leg, &leg], 1, 4).remove(0);
        inputs[1] = x.clone();
        inputs[count - 1] = x;
        let stack = StackedTensorMap::pack(&inputs)
            .unwrap()
            .place(cuda)
            .unwrap();
        let before = cuda_transfer_stats();
        let got = rejected(stack.eigh_full(cuda, &[0, 1], &[2, 3], HermitianTol::DEFAULT));
        let counts = delta(cuda_transfer_stats(), before);
        let fault = MemberFault::NotHermitian;
        assert_eq!(got, vec![(1, fault), (count - 1, fault)]);
        assert_eq!(
            (counts.solver_calls, counts.small_factor_launches),
            (0, 0),
            "no solver launch"
        );
        assert_eq!(counts.d2h_calls, 1, "one admission download at B={count}");
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn mixed_scale_admission_verdicts_equal_device_eager_per_member() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let (leg, _) = u1_legs();
    let h = hermitian_members(&[&leg, &leg], 1, 5).remove(0);
    let x = members::<_, f64>(&[&leg, &leg], &[&leg, &leg], 1, 9).remove(0);
    let skewed = h.axpby(engine, 1.0, &x, 2f64.powi(-30)).unwrap();
    let admitted = h.axpby(engine, 1.0, &x, 2f64.powi(-60)).unwrap();
    let mut inputs = Vec::new();
    for exponent in [0, -1000, 1000, -1060] {
        let s = 2f64.powi(exponent);
        inputs.extend([
            h.scale(engine, s).unwrap(),
            skewed.scale(engine, s).unwrap(),
            admitted.scale(engine, s).unwrap(),
        ]);
    }
    let expected: Vec<_> = inputs
        .iter()
        .enumerate()
        .filter(|(_, input)| {
            input
                .place(cuda)
                .unwrap()
                .eigh_full(
                    cuda,
                    &codomain_axes(input),
                    &domain_axes(input),
                    HermitianTol::DEFAULT,
                )
                .is_err()
        })
        .map(|(member, _)| (member, MemberFault::NotHermitian))
        .collect();
    assert!(
        expected.len() >= 3 && expected.len() < inputs.len(),
        "{expected:?}"
    );
    let stack = StackedTensorMap::pack(&inputs)
        .unwrap()
        .place(cuda)
        .unwrap();
    assert_eq!(
        rejected(stack.eigh_full(cuda, &[0, 1], &[2, 3], HermitianTol::DEFAULT)),
        expected
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn non_finite_entries_and_eigenvalues_reject_their_members() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let (leg, _) = u1_legs();
    let mut inputs = single_leg(&leg, 5, |_, _, _| 1.0);
    inputs[1] = inputs[1].scale(engine, f64::NAN).unwrap();
    let stack = StackedTensorMap::pack(&inputs)
        .unwrap()
        .place(cuda)
        .unwrap();
    assert_eq!(
        rejected(stack.eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)),
        vec![(1, MemberFault::NotHermitian)]
    );

    // Finite, admitted, but `2M` overflows in the solver.
    let huge = f64::MAX / 1.5;
    let mut inputs = single_leg(&leg, 5, |_, _, _| 1.0);
    inputs[0] = inputs[0].scale(engine, huge).unwrap();
    inputs[3] = inputs[3].scale(engine, huge).unwrap();
    let eager: Vec<Option<bool>> = inputs
        .iter()
        .map(|input| {
            match input.place(cuda).unwrap().eigh_full(
                cuda,
                &codomain_axes(input),
                &domain_axes(input),
                HermitianTol::DEFAULT,
            ) {
                Ok(_) => None,
                Err(error) => Some(matches!(
                    error,
                    symtn::Error::Operation(operation) if matches!(
                        *operation,
                        symtn::error::OperationError::Dense(
                            symtn_dense::DenseError::NumericalFailure {
                                op: symtn_dense::EIGH_EIGENVALUE_CHECK,
                                ..
                            }
                        )
                    )
                )),
            }
        })
        .collect();
    assert_eq!(
        eager,
        [Some(true), None, None, Some(true), None],
        "eager reports the overflow as Host's numerical failure"
    );
    let stack = StackedTensorMap::pack(&inputs)
        .unwrap()
        .place(cuda)
        .unwrap();
    let fault = MemberFault::NonFiniteEigenvalue;
    assert_eq!(
        rejected(stack.eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)),
        vec![(0, fault), (3, fault)]
    );

    // Member 1 overflows only in a sector the kernel solves, member 3 only
    // in the one the provider solves.
    let cuda = &mut cuda_engine_on(CudaSmallFactorCosts::ALL_KERNEL);
    let leg = mixed_route_leg();
    let inputs: Vec<_> = (0..5)
        .map(|member| {
            TensorMap::from_subblock_fn(engine, [&leg], [&leg], |trees, index| {
                let overflows = match member {
                    1 => *trees.coupled() == symtn::sector::U1Irrep::new(0).unwrap(),
                    3 => *trees.coupled() == symtn::sector::U1Irrep::new(1).unwrap(),
                    _ => false,
                };
                if overflows {
                    huge
                } else {
                    f64::from(u8::from(index[0] == index[1]))
                }
            })
            .unwrap()
        })
        .collect();
    let stack = StackedTensorMap::pack(&inputs)
        .unwrap()
        .place(cuda)
        .unwrap();
    assert_eq!(
        rejected(stack.eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)),
        vec![(1, fault), (3, fault)]
    );
}

/// One device call on `inputs`, every member checked gauge-free
/// ([`check_spectral`]) against `oracles` when given and against the Host
/// stack of the same members, every stored entry of `d` against its
/// `diagview` ([`assert_diagonal_only`]), and at `B = 1` gauge-free against
/// device eager.
fn check_complex_device_batch<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    what: &str,
    inputs: &[TensorMap<R, D>],
    oracles: Option<&[Vec<SectorOracle<<R as symtn::sector::SectorCodec>::Sector>>]>,
) where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Clone + PartialEq + Debug,
    D: ComplexPayload + symtn::bounds::CudaFactorizationPayload,
{
    let host_stack = StackedTensorMap::pack(inputs).unwrap();
    let rows = codomain_axes(&inputs[0]);
    let cols = domain_axes(&inputs[0]);
    let host = host_stack
        .eigh_full(engine, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();

    let stack = host_stack.place(cuda).unwrap();
    let output = stack
        .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();
    assert_diagonal_only::<R, D>(engine, cuda, what, &output.d);
    let d_stack = output.d.place(&mut symtn::CpuEngine::serial()).unwrap();
    let v_stack = output.v.place(&mut symtn::CpuEngine::serial()).unwrap();
    for (member, input) in inputs.iter().enumerate() {
        let what = format!("{what} {} member {member}/{}", D::NAME, inputs.len());
        let d = d_stack.member(engine, member).unwrap();
        let v = v_stack.member(engine, member).unwrap();
        if let Some(oracles) = oracles {
            check_spectral(
                &format!("{what} vs oracle"),
                input,
                &d,
                &v,
                Some(&oracles[member]),
            );
        }
        let reference = spectral_reference(
            &host.d.member(engine, member).unwrap(),
            &host.v.member(engine, member).unwrap(),
        );
        check_spectral(&format!("{what} vs Host"), input, &d, &v, Some(&reference));
        if inputs.len() == 1 {
            let Eigh {
                d: eager_d,
                v: eager_v,
            } = input
                .place(cuda)
                .unwrap()
                .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap();
            let eager = spectral_reference(
                &eager_d.place(&mut symtn::CpuEngine::serial()).unwrap(),
                &eager_v.place(&mut symtn::CpuEngine::serial()).unwrap(),
            );
            check_spectral(
                &format!("{what} vs device eager"),
                input,
                &d,
                &v,
                Some(&eager),
            );
        }
    }
}

/// Stacks of one and of three members pass [`check_complex_device_batch`]
/// against the hand-made spectral oracle.
fn complex_device_case<R, D>(label: &str, leg: GradedSpace<R>)
where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Clone + PartialEq + Debug,
    D: ComplexPayload + symtn::bounds::CudaFactorizationPayload,
{
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for count in [1, 3] {
        let (inputs, oracles) = spectral_members::<R, D>(&leg, count, 0);
        check_complex_device_batch(engine, cuda, label, &inputs, Some(&oracles));
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn complex_device_members_equal_the_spectral_oracle_and_the_host_stack() {
    // Coupled-sector orders on both sides of 32, where the batched solver
    // changes its internal algorithm; a dual non-self-dual U(1) leg and a
    // non-Abelian SU(2) leg.
    let u1 = crate::legs::u1_leg(&[(-1, 4), (0, 31), (1, 33), (2, 48)])
        .dual()
        .unwrap();
    let su2 = crate::legs::su2_leg(&[(0, 5), (1, 33), (2, 3)]);
    complex_device_case::<_, Complex64>("dual u1", u1.clone());
    complex_device_case::<_, Complex32>("dual u1", u1);
    complex_device_case::<_, Complex64>("su2", su2.clone());
    complex_device_case::<_, Complex32>("su2", su2);
}

fn complex_device_multi_tree_case<R, D>(label: &str, codomain: &[&GradedSpace<R>])
where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Clone + PartialEq + Debug,
    D: ComplexPayload + symtn::bounds::CudaFactorizationPayload,
{
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let inputs = complex_hermitian_members::<R, D>(codomain, 2, 3);
    assert!(inputs[0].subblock_count() > 3, "{label}: several blocks");
    check_complex_device_batch(engine, cuda, label, &inputs, None);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn complex_device_members_with_several_trees_per_sector_equal_the_host_stack() {
    let (su2, _) = su2_legs();
    let (fz2u1, _) = fz2u1_legs();
    let fz2u1_dual = fz2u1.dual().unwrap();
    complex_device_multi_tree_case::<_, Complex64>("su2", &[&su2, &su2]);
    complex_device_multi_tree_case::<_, Complex32>("su2", &[&su2, &su2]);
    complex_device_multi_tree_case::<_, Complex64>("fz2u1", &[&fz2u1, &fz2u1_dual]);
    complex_device_multi_tree_case::<_, Complex32>("fz2u1", &[&fz2u1, &fz2u1_dual]);
}

fn complex_symmetric_device_member_is_rejected<D>()
where
    D: ComplexPayload + symtn::bounds::CudaFactorizationPayload,
{
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let (leg, _) = u1_legs();
    // `Sᵀ = S` with imaginary off-diagonal entries: equal to its transpose,
    // not to its conjugate transpose.
    let symmetric = TensorMap::<_, D>::from_subblock_fn(engine, [&leg], [&leg], |_, index| {
        let (lo, hi) = (index[0].min(index[1]), index[0].max(index[1]));
        D::entry(1.0 + lo as f64, (hi - lo) as f64 / 2.0)
    })
    .unwrap();
    let (mut inputs, _) = spectral_members::<_, D>(&leg, 3, 0);
    inputs[1] = symmetric;
    let stack = StackedTensorMap::pack(&inputs)
        .unwrap()
        .place(cuda)
        .unwrap();
    let before = cuda_transfer_stats();
    let got = rejected(stack.eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT));
    let counts = delta(cuda_transfer_stats(), before);
    assert_eq!(got, vec![(1, MemberFault::NotHermitian)], "{}", D::NAME);
    assert_eq!(
        (counts.solver_calls, counts.small_factor_launches),
        (0, 0),
        "{}: no solver launch",
        D::NAME
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_complex_symmetric_device_member_is_rejected_before_any_solver_launch() {
    complex_symmetric_device_member_is_rejected::<Complex64>();
    complex_symmetric_device_member_is_rejected::<Complex32>();
}

/// The eigenvalue stack of a payload `D`.
type RealStack<R, D> = StackedTensorMap<
    R,
    <D as symtn::bounds::FactorScalar>::Real,
    symtn::CudaStorage<<D as symtn::bounds::FactorScalar>::Real>,
>;

/// Every stored entry of every member's `d`: the member's real spectrum on
/// the diagonal and exactly zero elsewhere, in every coupled sector.
fn assert_diagonal_only<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    what: &str,
    d: &RealStack<R, D>,
) where
    R: DeviceRule,
    <R as symtn::sector::SectorCodec>::Sector: Clone + PartialEq + Debug,
    D: symtn::bounds::CudaFactorizationPayload
        + symtn::bounds::FactorScalar<Real: crate::numerics::Numeric>,
{
    let spectra = d.diagview(cuda).unwrap();
    let d = d.place(&mut symtn::CpuEngine::serial()).unwrap();
    for member in 0..d.len() {
        let matrices = crate::sector_matrices!(engine, &d.member(engine, member).unwrap());
        assert_eq!(
            matrices.len(),
            spectra.len(),
            "{what}: one spectrum per sector"
        );
        for entry in &spectra {
            let n = entry.values.len() / d.len();
            let values = &entry.values[member * n..][..n];
            let (_, m) = matrices.iter().find(|(s, _)| s == &entry.sector).unwrap();
            assert_eq!((m.rows, m.cols), (n, n), "{what}: diagonal length");
            for j in 0..n {
                for (i, &diagonal) in values.iter().enumerate() {
                    let value = m.at(i, j);
                    let re = if i == j { diagonal.into() } else { 0.0_f64 };
                    assert!(
                        value.re.to_bits() == re.to_bits() && value.im.to_bits() == 0,
                        "{what}: member {member} {:?} d[{i},{j}] = {value}",
                        entry.sector
                    );
                }
            }
        }
    }
}

/// A stack of another engine is refused before any device work, by both
/// methods.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_stack_of_another_engine_is_refused() {
    let first = &mut crate::common::cuda_engine();
    let second = &mut crate::common::cuda_engine();
    let (leg, _) = u1_legs();
    let stack = StackedTensorMap::pack(&hermitian_members(&[&leg], 2, 7))
        .unwrap()
        .place(first)
        .unwrap();
    let before = cuda_transfer_stats();
    assert!(matches!(
        stack.eigh_full(second, &[0], &[1], HermitianTol::DEFAULT),
        Err(BatchError::Operation(symtn::Error::PlacementMismatch))
    ));
    assert!(matches!(
        stack.diagview(second),
        Err(symtn::Error::PlacementMismatch)
    ));
    assert_eq!(cuda_transfer_stats(), before);
}
