//! One function set written against [`TensorStore`], run on Host storage and
//! type-checked on the device storages; `autodiff_tests` runs it on tracked
//! storage.

use symtn::bounds::{FactorizationScalar, TensorRule, TensorStore};
use symtn::sector::{
    charge, CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory,
    U1FusionRule,
};
use symtn::{Complex64, CpuEngine, ExecContext, Svd, Truncation};

use super::*;
use crate::contract;

type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;

fn normalize<R, D, S>(
    cx: &mut (impl ExecContext + ?Sized),
    t: &TensorMap<R, D, S>,
) -> Result<TensorMap<R, D, S>, Error>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: TensorStore<R, D>,
{
    t.normalize(cx)
}

fn two_site<R, D, S>(
    cx: &mut (impl ExecContext + ?Sized),
    a: &TensorMap<R, D, S>,
    b: &TensorMap<R, D, S>,
) -> Result<[TensorMap<R, D, S>; 2], Error>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
    S: TensorStore<R, D>,
{
    let theta = a.compose(cx, b)?;
    let (Svd { u, s, vh }, _) = theta.svd_trunc(cx, &[0, 1], &[2, 3], &Truncation::rank(2))?;
    let s = s.convert::<D>(cx)?;
    let rest = s.compose(cx, &vh)?;
    Ok([u, normalize(cx, &rest)?])
}

fn apply<R, D, S>(
    cx: &mut (impl ExecContext + ?Sized),
    h: &TensorMap<R, D, S>,
    x: &TensorMap<R, D, S>,
) -> Result<TensorMap<R, D, S>, Error>
where
    TensorMap<R, D, S>: NetworkOperand<Error = Error>,
{
    contract!(cx, [l, p; r] := h[l; m] * h[p; q] * x[m, q; r])
}

/// `u` and `s · vh` of the two-site update, and `h` applied to `a`.
pub(super) fn sweep<R, D, S>(
    cx: &mut (impl ExecContext + ?Sized),
    [a, b, h]: [&TensorMap<R, D, S>; 3],
) -> Result<[TensorMap<R, D, S>; 3], Error>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
    S: TensorStore<R, D>,
    TensorMap<R, D, S>: NetworkOperand<Error = Error>,
{
    let [u, rest] = two_site(cx, a, b)?;
    Ok([u, rest, apply(cx, h, a)?])
}

type Host = TensorMap<U1FusionRule, f64>;

/// The operands of [`sweep`], and its results by the concrete Host calls.
pub(super) fn fixture(engine: &mut CpuEngine) -> ([Host; 3], [Host; 3]) {
    let v = &GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)]).unwrap();
    let a = Host::rand_with_seed(engine, [v, v], [v], 1).unwrap();
    let b = Host::rand_with_seed(engine, [v], [v, v], 2).unwrap();
    let h = Host::rand_with_seed(engine, [v], [v], 3).unwrap();
    let theta = a.compose(engine, &b).unwrap();
    let (Svd { u, s, vh }, _) = theta
        .svd_trunc(engine, &[0, 1], &[2, 3], &Truncation::rank(2))
        .unwrap();
    let rest = s.compose(engine, &vh).unwrap().normalize(engine).unwrap();
    let applied = contract!(engine, [l, p; r] := h[l; m] * h[p; q] * a[m, q; r]).unwrap();
    ([a, b, h], [u, rest, applied])
}

#[track_caller]
pub(super) fn assert_same(got: &[Host; 3], want: &[Host; 3]) {
    for (got, want) in got.iter().zip(want) {
        let (got, want) = (got.dense_data().unwrap(), want.dense_data().unwrap());
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{got} against {want}");
        }
    }
}

/// A table rule with complex symbols has the bound on `S` too.
pub(super) fn assert_table_store<S: TensorStore<Table, Complex64>>() {}

#[test]
fn generic_sweep_on_host() {
    assert_table_store::<Vec<Complex64>>();
    let engine = &mut CpuEngine::serial();
    let ([a, b, h], want) = fixture(engine);
    assert_same(&sweep(engine, [&a, &b, &h]).unwrap(), &want);
}

/// Compiles only: a device tensor needs a GPU to exist.
#[cfg(feature = "cuda")]
#[test]
fn generic_sweep_type_checks_on_devices() {
    type On<S> = TensorMap<U1FusionRule, f64, S>;
    let _ = |cx: &mut symtn::CudaEngine, t: [&On<CudaStorage<f64>>; 3]| sweep(cx, t);
    let _ = |cx: &mut symtn::HeteroEngine, t: [&On<Mixed<f64>>; 3]| sweep(cx, t);
}
