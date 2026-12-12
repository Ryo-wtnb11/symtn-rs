//! Real-device gates for a real-coefficient fusion-only rule: the planar
//! operations (crossing-free `transpose`, `compose`, a braid whose only
//! crossing involves the unit) match the Host, the planar contraction built
//! from them on the device matches the Host `planar_contract`, which itself
//! has no device route, and every operation that needs an R-symbol is
//! refused with its typed error.
//!
//! The rule is the Fibonacci fusion category without its braiding, admitted
//! as a checked-Generic [`CategoryRule`] with `f64` symbols. fusion-symbols
//! ships no real-scalar anyonic or unbraided category: its tables are
//! complex, and a unitary braiding with real R is symmetric. Fibonacci's F
//! is real in the table's gauge, so the fixture keeps the table's F,
//! dimensions and Frobenius–Schur phases and drops R and the twists.
//!
//! The unit braid is also checked against the source data (TensorKit
//! `artin_braid` gives coefficient one); the Host table suites
//! (`table_planar_contract.rs`, `table_fusion_only.rs`) hold the
//! TensorKit-valued oracles.
//!
//! Run with `cargo test -p symtn --no-default-features --features
//! cuda,cpu-faer --test integration typed_cuda_fusion_only:: -- --ignored
//! --test-threads=1` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use crate::numerics::{self, Numeric};
use fusion_symbols::category::{BraidingStyle, FusionCategory, FusionStyle};
use num_complex::Complex64;
use symtn::expert::cuda_transfer_stats;
use symtn::sector::{
    BraidingStyleKind, CategoryRule, CheckedGenericAdmissionMode, EnumeratedCodec, TableCategory,
    TableError, TableObject,
};
use symtn::typed::{
    BraidingOp, CheckedGenericPlanError, ContractSpec, CoreError, CudaPayload, Engine, Error,
    GenericTensorError, GradedSpace, OperationError, Runtime, TensorMap, TensorScalar,
};

/// Fibonacci's fusion category with real symbols and no braiding.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RealFibonacci(TableCategory);

#[derive(Debug)]
enum RealError {
    Table(TableError),
    /// A table value with a nonzero imaginary part.
    NotReal,
}

impl std::fmt::Display for RealError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Table(error) => error.fmt(formatter),
            Self::NotReal => formatter.write_str("a table value is not real"),
        }
    }
}

impl std::error::Error for RealError {}

fn real(value: Complex64) -> Result<f64, RealError> {
    if value.im == 0.0 {
        Ok(value.re)
    } else {
        Err(RealError::NotReal)
    }
}

impl FusionCategory for RealFibonacci {
    type Object = TableObject;
    type Scalar = f64;
    type FSymbol = f64;
    type RSymbol = f64;
    type Fusion<'a> = <TableCategory as FusionCategory>::Fusion<'a>;
    type Error = RealError;

    fn fusion_style(&self) -> FusionStyle {
        self.0.fusion_style()
    }
    fn braiding_style(&self) -> BraidingStyle {
        BraidingStyle::None
    }
    fn unit(&self) -> TableObject {
        self.0.unit()
    }
    fn contains(&self, a: &TableObject) -> bool {
        self.0.contains(a)
    }
    fn dual(&self, a: &TableObject) -> TableObject {
        self.0.dual(a)
    }
    fn dim(&self, a: &TableObject) -> f64 {
        self.0.dim(a)
    }
    fn frobenius_schur_phase(&self, a: &TableObject) -> Result<f64, RealError> {
        real(self.0.frobenius_schur_phase(a).map_err(RealError::Table)?)
    }
    fn frobenius_schur_indicator(&self, a: &TableObject) -> f64 {
        self.0.frobenius_schur_indicator(a).re
    }
    fn twist(&self, _: &TableObject) -> Result<f64, RealError> {
        Err(RealError::Table(TableError::NoBraiding))
    }
    fn fusion<'a>(
        &'a self,
        a: &TableObject,
        b: &TableObject,
    ) -> Result<Self::Fusion<'a>, RealError> {
        self.0.fusion(a, b).map_err(RealError::Table)
    }
    fn nsymbol(&self, a: &TableObject, b: &TableObject, c: &TableObject) -> Result<u32, RealError> {
        self.0.nsymbol(a, b, c).map_err(RealError::Table)
    }
    fn f_symbol(
        &self,
        a: &TableObject,
        b: &TableObject,
        c: &TableObject,
        d: &TableObject,
        e: &TableObject,
        f: &TableObject,
    ) -> Result<f64, RealError> {
        real(
            self.0
                .f_symbol(a, b, c, d, e, f)
                .map_err(RealError::Table)?,
        )
    }
    fn r_symbol(
        &self,
        _: &TableObject,
        _: &TableObject,
        _: &TableObject,
    ) -> Result<f64, RealError> {
        Err(RealError::Table(TableError::NoBraiding))
    }
    fn has_trivial_associator_gauge(&self) -> bool {
        self.0.has_trivial_associator_gauge()
    }
    fn has_canonical_unit(&self) -> bool {
        self.0.has_canonical_unit()
    }
    fn object_count(&self) -> Result<Option<u64>, fusion_symbols::category::EnumerationError> {
        self.0.object_count()
    }
    fn object_at(
        &self,
        index: u64,
    ) -> Result<TableObject, fusion_symbols::category::EnumerationError> {
        self.0.object_at(index)
    }
    fn object_index(
        &self,
        a: &TableObject,
    ) -> Result<u64, fusion_symbols::category::EnumerationError> {
        self.0.object_index(a)
    }
}

type Fib = CategoryRule<RealFibonacci, EnumeratedCodec<CheckedGenericAdmissionMode>>;
type Host<D> = TensorMap<Fib, D>;

trait Payload: TensorScalar + CudaPayload + Numeric {}
impl<D: TensorScalar + CudaPayload + Numeric> Payload for D {}

fn rule() -> Arc<Fib> {
    let category = RealFibonacci(TableCategory::fibonacci());
    Arc::new(CategoryRule::try_new(category, EnumeratedCodec::new()).unwrap())
}

/// The leg of `(unit, τ)` degeneracies.
fn leg(rule: &Arc<Fib>, unit: usize, tau: usize) -> GradedSpace<Fib> {
    let category = rule.category();
    let sectors = [
        (category.unit(), unit),
        (category.object_at(1).unwrap(), tau),
    ]
    .into_iter()
    .filter(|&(_, degeneracy)| degeneracy > 0);
    GradedSpace::try_new(Arc::clone(rule), sectors).unwrap()
}

#[track_caller]
fn assert_same<D: Payload>(what: &str, got: &Host<D>, want: &Host<D>, terms: usize) {
    assert_eq!(got.codomain(), want.codomain(), "{what}: codomain");
    assert_eq!(got.domain(), want.domain(), "{what}: domain");
    let want = want.dense_data().unwrap();
    assert!(
        want.iter().any(|value| value.wide().norm() > 1e-3),
        "{what}: nonzero oracle"
    );
    numerics::assert_slices_close(what, got.dense_data().unwrap(), want, terms);
}

/// Asserts that `body` downloads nothing: the device op did not round-trip
/// through the Host.
fn on_device<T>(what: &str, body: impl FnOnce() -> T) -> T {
    let before = cuda_transfer_stats();
    let value = body();
    assert_eq!(
        cuda_transfer_stats().d2h_calls,
        before.d2h_calls,
        "{what}: no download"
    );
    value
}

fn planar_operations<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    what: &str,
) {
    let runtime = Runtime::new();
    let fib = rule();
    let (v, b) = (leg(&fib, 0, 1), leg(&fib, 2, 3));

    // Golden-chain two-site H_eff: θ′[l s1 s2; r] := H[s1 s2; t1 t2] θ[l t1 t2; r],
    // the output rotated by the planar spec.
    let h = Host::<D>::rand_with_seed(cpu, &runtime, [&v, &v], [&v, &v], 1).unwrap();
    let theta = Host::<D>::rand_with_seed(cpu, &runtime, [&b, &v, &v], [&b], 2).unwrap();
    let terms = theta.dense_data().unwrap().len();
    let (dh, dtheta) = (h.place(cuda).unwrap(), theta.place(cuda).unwrap());
    let spec = ContractSpec {
        lhs: &[2, 3],
        rhs: &[1, 2],
        codomain: &[2, 0, 1],
        domain: &[3],
    };
    // `planar_contract` has no device route: the refusal comes before any
    // work, and its crossing-free steps run on the device instead.
    let refused = dh.planar_contract(cuda, &dtheta, &spec).unwrap_err();
    assert!(
        matches!(
            &refused,
            GenericTensorError::Facade(Error::UnsupportedOnDevice(_))
        ),
        "{what}: {refused:?}"
    );
    // `planarcontract!`'s own steps on the device: crossing-free transposes
    // of the operand and the output around one `compose`, against the Host
    // planar contraction.
    let theta_t = on_device(what, || dtheta.transpose(cuda, &[1, 2], &[0, 3]).unwrap());
    let by_steps = on_device(what, || {
        dh.compose(cuda, &theta_t)
            .unwrap()
            .transpose(cuda, &[2, 0, 1], &[3])
            .unwrap()
    })
    .place(&mut symtn::typed::CpuEngine::serial())
    .unwrap();
    let host = h.planar_contract(cpu, &theta, &spec).unwrap();
    assert_same(
        &format!("{what}: planar_contract by device steps"),
        &by_steps,
        &host,
        terms,
    );

    // The full planar rotation and its inverse.
    let t = Host::<D>::rand_with_seed(cpu, &runtime, [&b, &v, &v], [&v], 3).unwrap();
    let terms = t.dense_data().unwrap().len();
    let dt = t.place(cuda).unwrap();
    let rotated = on_device(what, || dt.transpose(cuda, &[3], &[2, 1, 0]).unwrap());
    assert_same(
        &format!("{what}: transpose"),
        &rotated
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap(),
        &t.transpose(cpu, &[3], &[2, 1, 0]).unwrap(),
        terms,
    );
    let back = rotated.transpose(cuda, &[3, 2, 1], &[0]).unwrap();
    assert_same(
        &format!("{what}: transpose round trip"),
        &back.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
        &t,
        terms,
    );

    let a = Host::<D>::rand_with_seed(cpu, &runtime, [&b, &v], [&b], 4).unwrap();
    let c = Host::<D>::rand_with_seed(cpu, &runtime, [&b], [&v, &b], 5).unwrap();
    let (da, dc) = (a.place(cuda).unwrap(), c.place(cuda).unwrap());
    let got = on_device(what, || da.compose(cuda, &dc).unwrap());
    assert_same(
        &format!("{what}: compose"),
        &got.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
        &a.compose(cpu, &c).unwrap(),
        terms,
    );

    // A braid whose only crossing involves the unit needs no R-symbol: the
    // leg reorder leaves every stored coefficient unchanged.
    let unit = leg(&fib, 1, 0);
    let u = Host::<D>::rand_with_seed(cpu, &runtime, [&unit, &b], [&b], 6).unwrap();
    let got = on_device(what, || {
        u.place(cuda)
            .unwrap()
            .braid(cuda, &[1, 0], &[2], &[0, 1, 2])
            .unwrap()
    })
    .place(&mut symtn::typed::CpuEngine::serial())
    .unwrap();
    let host = u.braid(cpu, &[1, 0], &[2], &[0, 1, 2]).unwrap();
    assert_same(&format!("{what}: unit braid"), &got, &host, 1);
    numerics::assert_slices_close(
        &format!("{what}: unit braid keeps the coefficients"),
        got.dense_data().unwrap(),
        u.dense_data().unwrap(),
        1,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_fusion_only_planar_operations_match_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    assert_eq!(
        symtn::sector::CheckedGenericFusion::braiding_style(&*rule()),
        BraidingStyleKind::NoBraiding
    );
    planar_operations::<f64>(cpu, cuda, "Fibonacci f64");
    planar_operations::<Complex64>(cpu, cuda, "Fibonacci c64");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_fusion_only_refuses_every_operation_that_needs_r() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let fib = rule();
    let mixed = leg(&fib, 1, 1);
    let source = Host::<f64>::rand_with_seed(cpu, &runtime, [&mixed, &mixed], [&mixed], 7)
        .unwrap()
        .place(cuda)
        .unwrap();

    // The τ-τ crossing needs R: the braid plan refuses it.
    let error = source.braid(cuda, &[1, 0], &[2], &[0, 1, 2]).unwrap_err();
    assert!(
        matches!(
            &error,
            GenericTensorError::Plan(CheckedGenericPlanError::Core(
                CoreError::UnsupportedSectorBraid {
                    style: BraidingStyleKind::NoBraiding,
                    ..
                }
            ))
        ),
        "{error:?}"
    );
    let error = source.permute(cuda, &[1, 0], &[2]).unwrap_err();
    assert!(
        matches!(
            &error,
            GenericTensorError::Facade(Error::Operation(operation)) if matches!(
                **operation,
                OperationError::UnsupportedBraidingStyle {
                    style: BraidingStyleKind::NoBraiding,
                    ..
                }
            )
        ),
        "{error:?}"
    );
    // TensorKit `blas_contract!` has no planar reading for a braided rule's
    // ordinary contraction; `planar_contract` is the entry.
    let other = Host::<f64>::rand_with_seed(cpu, &runtime, [&mixed], [&mixed], 8)
        .unwrap()
        .place(cuda)
        .unwrap();
    let error = source
        .contract(
            cuda,
            &other,
            &ContractSpec {
                lhs: &[0],
                rhs: &[0],
                codomain: &[0, 1],
                domain: &[2],
            },
        )
        .unwrap_err();
    assert!(
        matches!(
            &error,
            GenericTensorError::Facade(Error::Operation(operation)) if matches!(
                **operation,
                OperationError::UnsupportedContractionBraiding {
                    operation: BraidingOp::Contraction,
                    style: BraidingStyleKind::NoBraiding,
                }
            )
        ),
        "{error:?}"
    );
}
