//! Host gates of `StackedTensorMap::compose`.
//!
//! Every member must equal eager `compose` of its operands and the tree-keyed
//! `mul!` oracle of `prepared/mod.rs`, over U(1), SU(2) and fZ2xU(1), f64 and
//! c64, B in {1, 2, 17}, with inactive destination blocks.
//!
//! The composition is its own kind, not a contraction inferred from
//! its axes. A fermionic composition over a dual leg differs from the
//! contraction over the same legs by the supertrace sign, and composition
//! admits every braiding style while `contract` rejects non-symmetric ones.

use crate::common;
use crate::numerics;
use crate::prepared;

use crate::braiding_probe;

use std::fmt::Debug;

use num_complex::{Complex32, Complex64};
use std::sync::Arc;

use braiding_probe::{ProbeSector, RealBraidingProbe};
use symtn::sector::{
    CheckedFusionAlgebra, FermionParityIrrep, MultiplicityFreeRigidSymbols, ProductSector,
    SectorCodec, U1Irrep,
};
use symtn::{ContractSpec, Dest, Error, GradedSpace, StackedTensorMap, TensorMap};

use common::Payload;
use prepared::{block_matrix, compose_oracle, fz2u1_legs, members, su2_legs, u1_legs, Fz2U1Rule};

const MEMBER_COUNTS: [usize; 3] = [1, 2, 17];

fn equivalence<R, D>(label: &str, (v, w): (GradedSpace<R>, GradedSpace<R>))
where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::error::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as SectorCodec>::Sector: Debug,
    D: Payload,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _ = (Complex32::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    for count in MEMBER_COUNTS {
        let label = format!("{label} {} B={count}", D::NAME);
        let a = members::<R, D>(&[&v, &v], &[&w], count, 1);
        let b = members::<R, D>(&[&w], &[&v], count, 2);
        let lhs = StackedTensorMap::pack(&a).unwrap();
        let rhs = StackedTensorMap::pack(&b).unwrap();

        // `terms` = len(A), an upper bound on the inner dimension of a block.
        let terms = a[0].dense_data().unwrap().len();
        let mut oracles = Vec::new();
        for (x, y) in a.iter().zip(&b) {
            let eager = x.compose(engine, y).unwrap();
            let (oracle, unreached) = compose_oracle(x, y, &eager);
            assert!(unreached > 0, "{label}: fixture must have inactive blocks");
            assert!(
                eager.subblock_count() > unreached + 1,
                "{label}: several active blocks"
            );
            numerics::assert_nonzero_slices_close(
                &format!("{label}: eager"),
                eager.dense_data().unwrap(),
                &oracle,
                terms,
            );
            oracles.push(oracle);
        }

        let output = lhs.compose(engine, &rhs).unwrap();
        assert_eq!(output.len(), count);
        assert!(*output.signature() == a[0].compose(engine, &b[0]).unwrap().structure_signature());
        for (index, oracle) in oracles.iter().enumerate() {
            let member = output.member(engine, index).unwrap();
            numerics::assert_nonzero_slices_close(
                &format!("{label}: member {index}"),
                member.dense_data().unwrap(),
                oracle,
                terms,
            );
        }
    }
}

#[test]
fn stacked_compose_equals_eager_and_the_tree_oracle_per_member() {
    equivalence::<_, f64>("U1", u1_legs());
    equivalence::<_, Complex64>("U1", u1_legs());
    equivalence::<_, f64>("SU2", su2_legs());
    equivalence::<_, Complex64>("SU2", su2_legs());
    equivalence::<_, f64>("fZ2xU1", fz2u1_legs());
    equivalence::<_, Complex64>("fZ2xU1", fz2u1_legs());
}

#[test]
fn incompatible_stacks_are_typed_errors() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (v, w) = u1_legs();
    let lhs = members::<_, f64>(&[&v, &v], &[&w], 3, 1);
    let rhs = members::<_, f64>(&[&w], &[&v], 3, 2);
    let stack = |tensors: &[TensorMap<_, f64>]| StackedTensorMap::pack(tensors).unwrap();
    assert!(matches!(
        stack(&lhs).compose(engine, &stack(&rhs[..2])),
        Err(Error::InvalidArgument(m)) if m.contains("operand stacks have different member counts")
    ));
    // What: a leg mismatch is the error the eager composition reports.
    assert_eq!(
        stack(&rhs).compose(engine, &stack(&lhs)).err(),
        Some(rhs[0].compose(engine, &lhs[0]).unwrap_err())
    );
}

/// Every member of `output` against the eager composition and the tree-keyed
/// `mul!` oracle; returns the eager results.
fn assert_members_compose<R, D>(
    label: &str,
    output: &StackedTensorMap<R, D>,
    a: &[TensorMap<R, D>],
    b: &[TensorMap<R, D>],
) -> Vec<TensorMap<R, D>>
where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::error::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as SectorCodec>::Sector: Debug,
    D: Payload,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    assert_eq!(output.len(), a.len());
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(index, (x, y))| {
            let eager = x.compose(engine, y).unwrap();
            let (oracle, _) = compose_oracle(x, y, &eager);
            let terms = x.dense_data().unwrap().len();
            let member = output.member(engine, index).unwrap();
            numerics::assert_nonzero_slices_close(
                &format!("{label}: eager, member {index}"),
                eager.dense_data().unwrap(),
                &oracle,
                terms,
            );
            numerics::assert_nonzero_slices_close(
                &format!("{label}: stack, member {index}"),
                member.dense_data().unwrap(),
                &oracle,
                terms,
            );
            eager
        })
        .collect()
}

#[test]
fn fermionic_composition_is_not_the_contraction_over_the_same_legs() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: `V <- W'` composed with `W' <- V` over fZ2 x U(1), whose rhs
    // codomain is a dual leg. `compose` is TensorKit `mul!` (no twist);
    // `contract` over the same legs and output carries the supertrace sign: every block is
    // the composition's up to a sign, and the odd blocks flip.
    let rule = Arc::new(
        Fz2U1Rule::new(
            symtn::sector::FermionParityFusionRule,
            symtn::sector::U1FusionRule,
        )
        .unwrap(),
    );
    let even = |charge| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(charge).unwrap());
    let odd = |charge| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(charge).unwrap());
    let v = GradedSpace::new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)]).unwrap();
    let wd = GradedSpace::new(rule, [(even(0), 2), (odd(1), 2)])
        .unwrap()
        .dual()
        .unwrap();
    let spec = ContractSpec::new(&[1], &[0], &[0], &[1]);
    for count in MEMBER_COUNTS {
        let label = format!("fZ2xU1 dual leg B={count}");
        let a = members::<_, f64>(&[&v], &[&wd], count, 7);
        let b = members::<_, f64>(&[&wd], &[&v], count, 8);
        let (lhs, rhs) = (
            StackedTensorMap::pack(&a).unwrap(),
            StackedTensorMap::pack(&b).unwrap(),
        );
        let composed = lhs.compose(engine, &rhs).unwrap();
        let eager = assert_members_compose(&label, &composed, &a, &b);
        let contracted = lhs.contract(engine, &rhs, spec).unwrap();
        assert!(*composed.signature() == *contracted.signature());
        for (index, (x, y)) in a.iter().zip(&b).enumerate() {
            let mut flipped = 0;
            let expected = x.contract(engine, y, spec).unwrap();
            let member = contracted.member(engine, index).unwrap();
            numerics::assert_nonzero_slices_close(
                &format!("{label}: contract, member {index}"),
                member.dense_data().unwrap(),
                expected.dense_data().unwrap(),
                x.dense_data().unwrap().len(),
            );
            for block in 0..eager[index].subblock_count() {
                let (_, _, _, _, composed) = block_matrix(&eager[index], block);
                let (_, _, _, _, contracted) = block_matrix(&member, block);
                if composed == contracted {
                    continue;
                }
                assert!(
                    composed.iter().zip(&contracted).all(|(c, t)| *c == -*t),
                    "{label}: member {index} block {block} differs by more than a sign"
                );
                flipped += 1;
            }
            assert!(
                flipped >= 1,
                "{label}: member {index}: the supertrace sign flips an odd block"
            );
        }
    }
}

fn non_symmetric_composition<const ANYONIC: bool>() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = Arc::new(RealBraidingProbe::<ANYONIC>);
    let v = GradedSpace::new(Arc::clone(&rule), [(ProbeSector, 2)]).unwrap();
    let w = GradedSpace::new(rule, [(ProbeSector, 3)]).unwrap();
    for count in [1, 2] {
        let label = format!("anyonic={ANYONIC} B={count}");
        let a = members::<_, f64>(&[&v, &v], &[&w], count, 3);
        let b = members::<_, f64>(&[&w], &[&v], count, 4);
        let (lhs, rhs) = (
            StackedTensorMap::pack(&a).unwrap(),
            StackedTensorMap::pack(&b).unwrap(),
        );
        let output = lhs.compose(engine, &rhs).unwrap();
        assert_members_compose(&label, &output, &a, &b);
        let spec = ContractSpec::new(&[2], &[0], &[0, 1], &[2]);
        let mut destination = lhs.compose(engine, &rhs).unwrap();
        for refused in [
            lhs.contract(engine, &rhs, spec).map(drop),
            lhs.contract_into(engine, &rhs, spec, Dest::scaled(&mut destination, 2.0, 0.5)),
        ] {
            assert!(
                matches!(
                    &refused,
                    Err(Error::Operation(error)) if matches!(
                        **error,
                        symtn::error::OperationError::UnsupportedContractionBraiding {
                            operation: symtn::error::BraidingOp::Contraction,
                            style,
                        } if !style.is_symmetric()
                    )
                ),
                "{label}: {refused:?}"
            );
        }
        for member in 0..count {
            let [kept, before] = [&destination, &output].map(|stack| {
                let member = stack.member(engine, member).unwrap();
                member.dense_data().unwrap().to_vec()
            });
            assert_eq!(kept, before, "{label}: the refused destination");
        }
    }
}

/// Composition admits every braiding style (TensorKit `mul!`
/// checks only the spaces), while `contract` and `contract_into` reject the
/// same geometry, the latter with its destination unchanged. Fibonacci, the
/// built-in anyonic rule, has complex symbols (`Scalar = Complex64`), which
/// stacks do not take (`R: MultiplicityFreeRigidSymbols<Scalar = f64>`), so
/// the real one-sector probes stand in for `Anyonic` and `NoBraiding`.
#[test]
fn non_symmetric_braiding_composes_and_contract_rejects_it() {
    non_symmetric_composition::<true>();
    non_symmetric_composition::<false>();
}
