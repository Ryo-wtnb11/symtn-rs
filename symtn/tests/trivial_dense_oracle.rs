//! The trivial rule is plain dense algebra: each operation equals the same
//! operation written as loops over a column-major array, TensorKit's
//! `Trivial` (`TensorMap(data, ℂ^2 ⊗ ℂ^3 ← ℂ^4)`). Leg dimensions are
//! pairwise distinct and the entries depend on every index, so a wrong axis
//! order or a transposed block fails.

use std::ops::{Add, Mul};
use std::sync::Arc;

use num_complex::Complex64;
use symtn::sector::{ProductFusionRule, ProductSector, TrivialFusionRule, TrivialIrrep};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{
    ContractSpec, CpuEngine, Direction, Eigh, FactorizationScalar, GradedSpace, HermitianTol, Qr,
    Runtime, SpectrumMagnitude, Svd, TensorMap, Truncation,
};

use crate::legs::u1_leg;
use crate::numerics::{self, Numeric};

trait Entry:
    FactorizationScalar
    + SpectrumMagnitude
    + Numeric
    + PartialEq
    + Add<Output = Self>
    + Mul<Output = Self>
{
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

/// `b(l, j) = l - 2 j + 0.5 + i (l + j)`.
fn b<D: Entry>(l: usize, j: usize) -> D {
    D::entry(l as f64 - 2.0 * j as f64 + 0.5, (l + j) as f64)
}

/// `A = ℂ^2 ⊗ ℂ^3 ← ℂ^4` with entries [`a`].
fn tensor_a<D: Entry>(engine: &mut CpuEngine, rt: &Runtime) -> TensorMap<TrivialFusionRule, D> {
    TensorMap::from_subblock_fn(engine, rt, [&space(2), &space(3)], [&space(4)], |_, x| {
        a(x[0], x[1], x[2])
    })
    .unwrap()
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

fn rearrangement<D: Entry>() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let t = tensor_a::<D>(engine, &rt);
    let moved = dense(&[4, 2, 3], |x| a(x[1], x[2], x[0]));
    let permuted = t.permute(engine, &[2, 0], &[1]).unwrap();
    assert_eq!(permuted.dense_data().unwrap(), moved, "permute");
    let braided = t.braid(engine, &[2, 0], &[1], &[0, 1, 2]).unwrap();
    assert_eq!(braided.dense_data().unwrap(), moved, "braid");
    let identity = dense(&[2, 3, 4], |x| a(x[0], x[1], x[2]));
    for direction in [Direction::Forward, Direction::Inverse] {
        let twisted = t.twist(engine, &[0, 2], direction).unwrap();
        assert_eq!(twisted.dense_data().unwrap(), identity, "twist");
        let flipped = t.flip(engine, &[0, 2], direction).unwrap();
        assert_eq!(flipped.dense_data().unwrap(), identity, "flip");
    }
}

#[test]
fn rearrangement_is_the_index_permutation() {
    rearrangement::<f64>();
    rearrangement::<Complex64>();
}

fn contraction<D: Entry>() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let t = tensor_a::<D>(engine, &rt);
    let zero = D::entry(0.0, 0.0);

    // C(l, i; k) = Σ_j a(i, j, k) b(l, j), B = ℂ^5 ← ℂ^3.
    let bt = TensorMap::from_subblock_fn(engine, &rt, [&space(5)], [&space(3)], |_, x| {
        b::<D>(x[0], x[1])
    })
    .unwrap();
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[1],
        codomain: &[2, 0],
        domain: &[1],
    };
    let want = dense(&[5, 2, 4], |x| {
        (0..3).fold(zero, |sum, j| sum + a::<D>(x[1], j, x[2]) * b(x[0], j))
    });
    let got = t.contract(engine, &bt, &spec).unwrap();
    numerics::assert_slices_close("contract", got.dense_data().unwrap(), &want, 3);

    // (A M)(i, j; l) = Σ_k a(i, j, k) b(k, l), M = ℂ^4 ← ℂ^5.
    let m = TensorMap::from_subblock_fn(engine, &rt, [&space(4)], [&space(5)], |_, x| {
        b::<D>(x[0], x[1])
    })
    .unwrap();
    let want = dense(&[2, 3, 5], |x| {
        (0..4).fold(zero, |sum, k| sum + a::<D>(x[0], x[1], k) * b(k, x[2]))
    });
    let got = t.compose(engine, &m).unwrap();
    numerics::assert_slices_close("compose", got.dense_data().unwrap(), &want, 4);

    // tr(i) = Σ_k a(i, k, k) on ℂ^2 ⊗ ℂ^3 ← ℂ^3.
    let square =
        TensorMap::from_subblock_fn(engine, &rt, [&space(2), &space(3)], [&space(3)], |_, x| {
            a::<D>(x[0], x[1], x[2])
        })
        .unwrap();
    let want = dense(&[2], |x| {
        (0..3).fold(zero, |sum, k| sum + a::<D>(x[0], k, k))
    });
    let got = square.trace_pairs(engine, &[(1, 2)]).unwrap();
    numerics::assert_slices_close("trace_pairs", got.dense_data().unwrap(), &want, 3);
}

#[test]
fn contraction_is_the_dense_sum() {
    contraction::<f64>();
    contraction::<Complex64>();
}

fn factorization<D: Entry>() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let t = tensor_a::<D>(engine, &rt);
    let want = t.dense_data().unwrap().to_vec();
    let Svd { u, s, vh } = t.svd_compact(engine, &[0, 1], &[2]).unwrap();
    let usv = u.compose(engine, &s).unwrap().compose(engine, &vh).unwrap();
    numerics::assert_slices_close_scaled("svd", usv.dense_data().unwrap(), &want, 6, 10.0);
    let Qr { q, r } = t.qr_compact(engine, &[0, 1], &[2]).unwrap();
    let qr = q.compose(engine, &r).unwrap();
    numerics::assert_slices_close_scaled("qr", qr.dense_data().unwrap(), &want, 6, 10.0);

    let h = t.adjoint(engine).unwrap().compose(engine, &t).unwrap();
    let Eigh { d, v } = h
        .eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)
        .unwrap();
    let vh = v.adjoint(engine).unwrap();
    let vdv = v.compose(engine, &d).unwrap().compose(engine, &vh).unwrap();
    let want = h.dense_data().unwrap();
    numerics::assert_slices_close_scaled("eigh", vdv.dense_data().unwrap(), want, 4, 10.0);

    // diag(3, 1, 0.5) cut to rank 1 discards the norm of (1, 0.5).
    let diagonal = TensorMap::from_subblock_fn(engine, &rt, [&space(3)], [&space(3)], |_, x| {
        let value = if x[0] == x[1] {
            [3.0, 1.0, 0.5][x[0]]
        } else {
            0.0
        };
        D::entry(value, 0.0)
    })
    .unwrap();
    let (Svd { s, .. }, kept) = diagonal
        .svd_trunc(engine, &[0], &[1], &Truncation::rank(1))
        .unwrap();
    assert_eq!(s.domain()[0].dim().unwrap(), 1.0);
    numerics::assert_close("svd_trunc error", kept.error, 1.25_f64.sqrt(), 2);
}

#[test]
fn factorizations_reconstruct() {
    factorization::<f64>();
    factorization::<Complex64>();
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

/// A zero-dimensional `ℂ^0` leg leaves no block and no payload.
#[test]
fn zero_dimensional_leg_is_empty() {
    let (engine, rt) = (&mut CpuEngine::serial(), Runtime::new());
    let t = TensorMap::<_, f64>::zeros(engine, &rt, [&space(0), &space(2)], [&space(3)]).unwrap();
    assert_eq!(t.subblock_count(), 0);
    assert!(t.dense_data().unwrap().is_empty());
}
