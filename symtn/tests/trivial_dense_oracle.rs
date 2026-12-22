//! The trivial rule's physical basis and its codec inside a product, against
//! TensorKit's `Trivial`, where a tensor is its dense array
//! (`TensorMap(data, ℂ^2 ⊗ ℂ^3 ← ℂ^4)`). Leg dimensions are pairwise
//! distinct and the entries depend on every index, so a wrong axis order
//! fails.

use std::sync::Arc;

use num_complex::Complex64;
use symtn::sector::{ProductFusionRule, ProductSector, TrivialFusionRule, TrivialIrrep};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, GradedSpace, Runtime, TensorMap, TensorScalar};

use crate::legs::u1_leg;

trait Entry: TensorScalar + PartialEq + std::fmt::Debug {
    fn entry(re: f64, im: f64) -> Self;
}

impl Entry for f64 {
    fn entry(re: f64, _: f64) -> Self {
        re
    }
}

impl Entry for Complex64 {
    fn entry(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

fn space(dim: usize) -> GradedSpace<TrivialFusionRule> {
    GradedSpace::try_new(Arc::new(TrivialFusionRule::new()), [(TrivialIrrep, dim)]).unwrap()
}

/// `a(i, j, k) = 1 + i + 10 j + 100 k + i (i j - k)`.
fn a<D: Entry>(i: usize, j: usize, k: usize) -> D {
    D::entry((1 + i + 10 * j + 100 * k) as f64, (i * j) as f64 - k as f64)
}

/// Column-major `f` over `dims`.
fn dense<D>(dims: &[usize], f: impl Fn(&[usize]) -> D) -> Vec<D> {
    let mut index = vec![0; dims.len()];
    (0..dims.iter().product())
        .map(|mut linear| {
            for (slot, &dim) in index.iter_mut().zip(dims) {
                *slot = linear % dim;
                linear /= dim;
            }
            f(&index)
        })
        .collect()
}

/// Every split of `ℂ^2 ⊗ ℂ^3 ⊗ ℂ^4` into codomain and domain, so trees of
/// every vertex count (and parity) are expanded.
fn dense_round_trip<D: Entry>() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let legs = [space(2), space(3), space(4)];
    for split in 0..=3 {
        let (codomain, domain) = legs.split_at(split);
        let t = TensorMap::from_subblock_fn(engine, &rt, codomain, domain, |_, x| {
            a::<D>(x[0], x[1], x[2])
        })
        .unwrap();
        let physical = t.to_physical_dense(engine).unwrap();
        assert_eq!(physical.shape, [2, 3, 4]);
        let want = dense(&[2, 3, 4], |x| a(x[0], x[1], x[2]));
        assert_eq!(physical.data, want, "split {split}");
        let back = t.project_physical_dense(engine, &physical).unwrap();
        assert_eq!(back.dense_data().unwrap(), t.dense_data().unwrap());
    }
}

#[test]
fn physical_dense_is_the_array() {
    dense_round_trip::<f64>();
    dense_round_trip::<Complex64>();
}

/// `Trivial × U(1)` is not absorbed into U(1) (a distinct rule), but it
/// stores the same blocks: the plain U(1) tensor is the oracle.
#[test]
fn trivial_times_u1_stores_u1_blocks() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let charges = [(0, 2), (1, 3), (-1, 1)];
    let value = |charge: i32, x: &[usize]| f64::from(charge) + (x[0] + 4 * x[1] + 16 * x[2]) as f64;
    let plain = u1_leg(&charges);
    let u1 = TensorMap::<_, f64>::from_subblock_fn(
        engine,
        &rt,
        [&plain, &plain],
        [&plain],
        |trees, x| value(trees.coupled().charge(), x),
    )
    .unwrap();
    let rule = ProductFusionRule::<_, _>::try_new(TrivialFusionRule::new(), U1FusionRule).unwrap();
    let product = GradedSpace::try_new(
        Arc::new(rule),
        charges.map(|(q, n)| {
            (
                ProductSector::new(TrivialIrrep, U1Irrep::new(q).unwrap()),
                n,
            )
        }),
    )
    .unwrap();
    let both = TensorMap::<_, f64>::from_subblock_fn(
        engine,
        &rt,
        [&product, &product],
        [&product],
        |trees, x| value(trees.coupled().right().charge(), x),
    )
    .unwrap();
    assert_eq!(both.subblock_count(), u1.subblock_count());
    assert_eq!(both.dense_data().unwrap(), u1.dense_data().unwrap());
    let (u1, both) = (
        u1.permute(engine, &[2, 0], &[1]).unwrap(),
        both.permute(engine, &[2, 0], &[1]).unwrap(),
    );
    assert_eq!(both.dense_data().unwrap(), u1.dense_data().unwrap());
}
