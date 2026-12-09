//! Real-device gates for checked-Generic rules (SU(3) through
//! `LieGroupFusionRule`, outer multiplicity two in `8 ⊗ 8 → 8`) on CUDA:
//! transforms, twist, contraction, trace, elementwise, inner/norm and
//! materialize.
//!
//! Every case checks the device against the Host result of the same public
//! call. The Host checked path has its own oracles
//! (`checked_core_region_oracle.rs`, `checked_generic_trace_oracle.rs`,
//! `checked_generic_facade/transforms.rs`). Each family here also has an
//! inline oracle that shares no staging code with either engine: an inverse
//! round trip, a per-coupled-sector block product, the identity contraction
//! of a trace, the elementwise `a·x + b·y`, `Σ_c dim(c)⟨x_c, y_c⟩` with
//! `dim` from the SU(3) closed formula, and the conjugate-transposed adjoint
//! block.
//!
//! Run with `cargo test -p symtn --no-default-features --features
//! cuda,cpu-faer,cgc-gen --test integration typed_cuda_checked_generic:: --
//! --ignored --test-threads=1` on a CUDA host.

#![cfg(all(feature = "cuda", feature = "cgc-gen"))]

use std::sync::Arc;

use crate::numerics::{self, Numeric};
use num_complex::Complex64;
use symtn::expert::cuda_transfer_stats;
use symtn::sector::TypedSectorAdmission;
use symtn::sector::{
    CheckedGenericAdmissionMode, FermionParityFusionRule, FermionParityIrrep, LieGroupFusionRule,
    LieIrrep, ProductFusionRule, ProductSector,
};
use symtn::typed::{
    ContractSpec, CudaPayload, CudaStorage, Dest, Direction, Engine, FacadeError, GradedSpace,
    Runtime, TensorMap, TensorScalar, TypedTensorModeDispatch,
};

type Su3 = LieGroupFusionRule;
type Host<D> = TensorMap<Su3, D>;
type Device<D> = TensorMap<Su3, D, CudaStorage<D>>;

trait Payload: TensorScalar + CudaPayload + Numeric {}
impl<D: TensorScalar + CudaPayload + Numeric> Payload for D {}

fn su_irrep(labels: &[i64]) -> LieIrrep {
    fusion_symbols::lie::LieGroup::new(fusion_symbols::lie::GroupId::su(3).unwrap())
        .unwrap()
        .irrep(labels)
        .unwrap()
}

fn rule() -> Arc<Su3> {
    Arc::new(
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(
            fusion_symbols::lie::GroupId::su(3).unwrap(),
        )
        .unwrap(),
    )
}

/// `{1:1, 3:2, 3̄:1, 8:2}`: unequal degeneracies, a non-self-dual pair, and
/// the octet whose square holds the octet twice.
fn leg() -> GradedSpace<Su3> {
    GradedSpace::try_new(
        rule(),
        [
            (su_irrep(&[0, 0]), 1),
            (su_irrep(&[1, 0]), 2),
            (su_irrep(&[0, 1]), 1),
            (su_irrep(&[1, 1]), 2),
        ],
    )
    .unwrap()
}

/// `t : V ⊗ V ⊗ V' ← V`, `V' = V.dual()`.
fn rank4<D: Payload>(cpu: &mut dyn Engine, runtime: &Runtime, seed: u64) -> Host<D> {
    let v = leg();
    let vd = v.dual().unwrap();
    TensorMap::rand_with_seed(cpu, runtime, [&v, &v, &vd], [&v], seed).unwrap()
}

fn assert_has_second_vertex<R, D>(t: &TensorMap<R, D>, what: &str)
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    D: TensorScalar,
    FacadeError<R>: std::fmt::Debug,
{
    let found = (0..t.subblock_count()).any(|index| {
        let trees = t.subblock_fusion_trees(index).unwrap();
        trees
            .codomain_vertices()
            .iter()
            .chain(trees.domain_vertices())
            .any(|mu| mu.get() == 2)
    });
    assert!(found, "{what}: the fixture must hold a μ = 2 vertex");
}

fn assert_same<D: Payload>(what: &str, device: &Host<D>, host: &Host<D>, terms: usize) {
    assert_eq!(device.codomain(), host.codomain(), "{what}: codomain");
    assert_eq!(device.domain(), host.domain(), "{what}: domain");
    let (got, want) = (device.dense_data().unwrap(), host.dense_data().unwrap());
    assert!(
        want.iter().any(|value| value.wide().norm() > 1e-3),
        "{what}: nonzero oracle"
    );
    numerics::assert_slices_close(what, got, want, terms);
}

fn download<D: Payload>(cuda: &mut dyn Engine, t: &Device<D>) -> Host<D> {
    t.to_host(cuda).unwrap()
}

/// Asserts that `body` downloads nothing: the device op did not round-trip
/// through the Host.
fn on_device<T>(what: &str, body: impl FnOnce() -> T) -> T {
    let before = cuda_transfer_stats();
    let value = body();
    let after = cuda_transfer_stats();
    assert_eq!(after.d2h_calls, before.d2h_calls, "{what}: no download");
    value
}

fn transforms<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, 3);
    assert_has_second_vertex(&t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.to_cuda(cuda).unwrap();

    let host = t.permute(cpu, &[3, 0], &[2, 1]).unwrap();
    let got = on_device(what, || device.permute(cuda, &[3, 0], &[2, 1]).unwrap());
    assert_same(
        &format!("{what}: permute"),
        &download(cuda, &got),
        &host,
        terms,
    );
    let sorted = |data: &[D]| {
        let mut values: Vec<f64> = data.iter().map(|v| v.wide().norm()).collect();
        values.sort_by(f64::total_cmp);
        values
    };
    assert_ne!(
        sorted(t.dense_data().unwrap()),
        sorted(host.dense_data().unwrap()),
        "{what}: the permute recouples, not only reorders"
    );
    // Inverse round trip and norm preservation, independent of the staging.
    let back = got.permute(cuda, &[1, 3, 2], &[0]).unwrap();
    assert_same(
        &format!("{what}: round trip"),
        &download(cuda, &back),
        &t,
        terms,
    );
    let (moved, kept) = (got.norm(cuda, 2.0).unwrap(), t.norm(cpu, 2.0).unwrap());
    assert!(
        (moved - kept).abs() <= numerics::tolerance::<D>(terms, kept),
        "{what}: permute keeps the norm, {moved} vs {kept}"
    );

    let host = t.braid(cpu, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap();
    let got = device.braid(cuda, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap();
    assert_same(
        &format!("{what}: braid"),
        &download(cuda, &got),
        &host,
        terms,
    );

    // A lazy-adjoint source replays through its parent (the result may stay
    // lazy, so both sides are materialized on their own engine).
    let host = t
        .adjoint(cpu)
        .unwrap()
        .permute(cpu, &[3, 0], &[2, 1])
        .unwrap()
        .materialize(cpu)
        .unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    let got = on_device(what, || {
        lazy.permute(cuda, &[3, 0], &[2, 1])
            .unwrap()
            .materialize(cuda)
            .unwrap()
    });
    assert_same(
        &format!("{what}: lazy-adjoint permute"),
        &download(cuda, &got),
        &host,
        terms,
    );

    // TensorKit's full planar rotation `transpose(t)`.
    let host = t.transpose(cpu, &[3], &[2, 1, 0]).unwrap();
    let got = device.transpose(cuda, &[3], &[2, 1, 0]).unwrap();
    assert_same(
        &format!("{what}: transpose"),
        &download(cuda, &got),
        &host,
        terms,
    );

    for split in 0..=4 {
        let host = t.repartition(cpu, split).unwrap();
        let got = device.repartition(cuda, split).unwrap();
        assert_same(
            &format!("{what}: repartition {split}"),
            &download(cuda, &got),
            &host,
            terms,
        );
    }

    // `_into` with beta outside {0, 1}.
    let (alpha, beta) = (D::from_real(0.7), D::from_real(-1.3));
    let mut host = t
        .permute(cpu, &[3, 0], &[2, 1])
        .unwrap()
        .scale(cpu, D::from_real(0.5))
        .unwrap();
    let mut got = host.to_cuda(cuda).unwrap();
    t.permute_into(cpu, &[3, 0], &[2, 1], Dest::scaled(&mut host, alpha, beta))
        .unwrap();
    on_device(what, || {
        device
            .permute_into(cuda, &[3, 0], &[2, 1], Dest::scaled(&mut got, alpha, beta))
            .unwrap()
    });
    assert_same(
        &format!("{what}: permute_into"),
        &download(cuda, &got),
        &host,
        terms,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_transforms_match_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    transforms::<f64>(cpu, cuda, "SU(3) f64");
    transforms::<Complex64>(cpu, cuda, "SU(3) c64");
    transforms::<f32>(cpu, cuda, "SU(3) f32");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_operations_refuse_a_cpu_engine() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let t = rank4::<f64>(cpu, &Runtime::new(), 3);
    let device = t.to_cuda(cuda).unwrap();
    assert!(device.permute(cpu, &[3, 0], &[2, 1]).is_err());
}

type FermionSu3 = ProductFusionRule<LieGroupFusionRule, FermionParityFusionRule>;

fn fermion_leg() -> GradedSpace<FermionSu3> {
    let su3 = LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(
        fusion_symbols::lie::GroupId::su(3).unwrap(),
    )
    .unwrap();
    GradedSpace::try_new(
        Arc::new(ProductFusionRule::try_new(su3, FermionParityFusionRule::new()).unwrap()),
        [
            (
                ProductSector::new(su_irrep(&[0, 0]), FermionParityIrrep::EVEN),
                1,
            ),
            (
                ProductSector::new(su_irrep(&[1, 1]), FermionParityIrrep::ODD),
                2,
            ),
            (
                ProductSector::new(su_irrep(&[1, 1]), FermionParityIrrep::EVEN),
                1,
            ),
            (
                ProductSector::new(su_irrep(&[1, 0]), FermionParityIrrep::ODD),
                1,
            ),
        ],
    )
    .unwrap()
}

/// SU(3) twists are trivial, so the device twist kernel is reached through
/// the fermionic product; θ = ±1 there, so a forward twist is its own inverse.
fn fermion_twist_and_braid<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let v = fermion_leg();
    let vd = v.dual().unwrap();
    let t = TensorMap::<FermionSu3, D>::rand_with_seed(cpu, &runtime, [&v, &v], [&vd], 5).unwrap();
    assert_has_second_vertex(&t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.to_cuda(cuda).unwrap();
    let close = |what: &str, got: &TensorMap<FermionSu3, D>, want: &TensorMap<FermionSu3, D>| {
        assert_eq!(got.codomain(), want.codomain(), "{what}: codomain");
        assert_eq!(got.domain(), want.domain(), "{what}: domain");
        numerics::assert_slices_close(
            what,
            got.dense_data().unwrap(),
            want.dense_data().unwrap(),
            terms,
        );
    };

    let host = t.twist(cpu, &[0, 2], Direction::Forward).unwrap();
    let got = on_device(what, || {
        device.twist(cuda, &[0, 2], Direction::Forward).unwrap()
    });
    close(
        &format!("{what}: twist"),
        &got.to_host(cuda).unwrap(),
        &host,
    );
    // Hand oracle: θ = (−1)^p per twisted leg of fZ2 parity p (SU(3) θ = 1),
    // so each subblock is the source block times (−1)^(p₀ + p₂).
    let got = got.to_host(cuda).unwrap();
    let mut flipped = 0;
    for ((trees, source), (_, twisted)) in t.subblocks().unwrap().zip(got.subblocks().unwrap()) {
        let odd = |sector: &ProductSector<LieIrrep, FermionParityIrrep>| {
            usize::from(*sector.right() == FermionParityIrrep::ODD)
        };
        let parity = odd(&trees.codomain_uncoupled()[0]) + odd(&trees.domain_uncoupled()[0]);
        let sign = D::from_real(if parity % 2 == 1 { -1.0 } else { 1.0 });
        flipped += parity % 2;
        for index in multi_indices(source.shape()) {
            let (want, got) = (
                *source.get(&index).unwrap() * sign,
                *twisted.get(&index).unwrap(),
            );
            numerics::assert_close(&format!("{what}: twist hand oracle"), got, want, 1);
        }
    }
    assert!(flipped > 0, "{what}: an odd leg flips a sign");
    let got = got.to_cuda(cuda).unwrap();
    let twice = got.twist(cuda, &[0, 2], Direction::Forward).unwrap();
    close(
        &format!("{what}: θ² = 1"),
        &twice.to_host(cuda).unwrap(),
        &t,
    );

    let host = t.braid(cpu, &[1, 0], &[2], &[0, 1, 2]).unwrap();
    let got = device.braid(cuda, &[1, 0], &[2], &[0, 1, 2]).unwrap();
    close(
        &format!("{what}: fermionic braid"),
        &got.to_host(cuda).unwrap(),
        &host,
    );

    // A fermionic contraction: its source moves carry the folded twist over
    // recoupling (Multi) blocks.
    let y = TensorMap::<FermionSu3, D>::rand_with_seed(cpu, &runtime, [&v], [&v, &v], 6).unwrap();
    let spec = ContractSpec {
        lhs: &[0],
        rhs: &[1],
        codomain: &[0, 2],
        domain: &[1, 3],
    };
    let host = t.contract(cpu, &y, &spec).unwrap();
    let dy = y.to_cuda(cuda).unwrap();
    let got = on_device(what, || device.contract(cuda, &dy, &spec).unwrap());
    let got = got.to_host(cuda).unwrap();
    assert_eq!(got.codomain(), host.codomain(), "{what}: contract codomain");
    assert_eq!(got.domain(), host.domain(), "{what}: contract domain");
    numerics::assert_slices_close(
        &format!("{what}: fermionic contract"),
        got.dense_data().unwrap(),
        host.dense_data().unwrap(),
        terms,
    );
}

/// Every multi-index of `shape`, first index fastest.
fn multi_indices(shape: &[usize]) -> Vec<Vec<usize>> {
    let total: usize = shape.iter().product();
    (0..total)
        .map(|mut flat| {
            shape
                .iter()
                .map(|&extent| {
                    let index = flat % extent;
                    flat /= extent;
                    index
                })
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_fermionic_su3_twist_and_braid_match_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    fermion_twist_and_braid::<f64>(cpu, cuda, "SU(3)⊠fZ2 f64");
    fermion_twist_and_braid::<Complex64>(cpu, cuda, "SU(3)⊠fZ2 c64");
}

/// Column-major coupled blocks of a Host tensor, keyed by coupled sector.
fn coupled_blocks<D: Payload>(t: &Host<D>) -> Vec<(LieIrrep, usize, usize, Vec<D>)> {
    t.blocks()
        .unwrap()
        .map(|(sector, block)| {
            let (rows, cols) = (block.rows(), block.cols());
            let mut data = Vec::with_capacity(rows * cols);
            for c in 0..cols {
                for r in 0..rows {
                    data.push(block.get(r, c).unwrap());
                }
            }
            (sector, rows, cols, data)
        })
        .collect()
}

fn contractions<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let v = leg();
    let vd = v.dual().unwrap();
    let a = Host::<D>::rand_with_seed(cpu, &runtime, [&v, &v], [&v, &v], 7).unwrap();
    let b = Host::<D>::rand_with_seed(cpu, &runtime, [&v, &v], [&v, &vd], 8).unwrap();
    assert_has_second_vertex(&a, what);
    let (da, db) = (a.to_cuda(cuda).unwrap(), b.to_cuda(cuda).unwrap());
    let inner = 4 * 2 * 2;

    // Block-product oracle: block(A ∘ B, c) = block(A, c) · block(B, c).
    let got = on_device(what, || da.compose(cuda, &db).unwrap());
    let got = download(cuda, &got);
    assert_same(
        &format!("{what}: compose"),
        &got,
        &a.compose(cpu, &b).unwrap(),
        inner,
    );
    let (lhs, rhs) = (coupled_blocks(&a), coupled_blocks(&b));
    let mut checked = 0;
    for (sector, rows, cols, data) in coupled_blocks(&got) {
        let (_, _, k, l) = lhs.iter().find(|(s, ..)| *s == sector).unwrap();
        let (_, _, _, r) = rhs.iter().find(|(s, ..)| *s == sector).unwrap();
        let mut want = vec![D::from_real(0.0); rows * cols];
        for j in 0..cols {
            for p in 0..*k {
                for i in 0..rows {
                    want[i + rows * j] = want[i + rows * j] + l[i + rows * p] * r[p + k * j];
                }
            }
        }
        numerics::assert_slices_close(&format!("{what}: block({sector:?})"), &data, &want, *k);
        checked += 1;
    }
    assert!(checked >= 3, "{what}: several coupled sectors");

    // A lazy-adjoint operand reads its parent's conjugated blocks.
    let lazy = da.adjoint(cuda).unwrap();
    let got = on_device(what, || lazy.compose(cuda, &db).unwrap());
    assert_same(
        &format!("{what}: lazy-adjoint compose"),
        &download(cuda, &got),
        &a.adjoint(cpu).unwrap().compose(cpu, &b).unwrap(),
        inner,
    );

    // A contraction whose operands need source transforms with Multi blocks.
    let t = rank4::<D>(cpu, &runtime, 9);
    let dt = t.to_cuda(cuda).unwrap();
    let spec = ContractSpec {
        lhs: &[0, 3],
        rhs: &[2, 0],
        codomain: &[0, 2],
        domain: &[1, 3],
    };
    let host = t.contract(cpu, &a, &spec).unwrap();
    let got = on_device(what, || dt.contract(cuda, &da, &spec).unwrap());
    assert_same(
        &format!("{what}: contract"),
        &download(cuda, &got),
        &host,
        inner,
    );

    let a_adjoint = a.adjoint(cpu).unwrap();
    let host_lazy = t.contract(cpu, &a_adjoint, &spec).unwrap();
    let got = on_device(what, || dt.contract(cuda, &lazy, &spec).unwrap());
    assert_same(
        &format!("{what}: lazy-adjoint contract"),
        &download(cuda, &got),
        &host_lazy,
        inner,
    );

    let (alpha, beta) = (D::from_real(0.7), D::from_real(-1.3));
    let mut host = host.scale(cpu, D::from_real(0.5)).unwrap();
    let mut got = host.to_cuda(cuda).unwrap();
    t.contract_into(cpu, &a, &spec, Dest::scaled(&mut host, alpha, beta))
        .unwrap();
    on_device(what, || {
        dt.contract_into(cuda, &da, &spec, Dest::scaled(&mut got, alpha, beta))
            .unwrap()
    });
    assert_same(
        &format!("{what}: contract_into"),
        &download(cuda, &got),
        &host,
        inner,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_contractions_match_block_products_and_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    contractions::<f64>(cpu, cuda, "SU(3) f64");
    contractions::<Complex64>(cpu, cuda, "SU(3) c64");
    contractions::<f32>(cpu, cuda, "SU(3) f32");
}

fn traces<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let v = leg();
    let t = Host::<D>::rand_with_seed(cpu, &runtime, [&v, &v, &v], [&v, &v], 11).unwrap();
    assert_has_second_vertex(&t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.to_cuda(cuda).unwrap();

    let host = t.trace_pairs(cpu, &[(0, 3)]).unwrap();
    let got = on_device(what, || device.trace_pairs(cuda, &[(0, 3)]).unwrap());
    assert_same(
        &format!("{what}: trace"),
        &download(cuda, &got),
        &host,
        terms,
    );

    // Tracing (0, 3) is contracting them with id(V ← V), on the device.
    let id = TensorMap::<_, D>::isomorphism(cpu, &runtime, [&v], [&v])
        .unwrap()
        .to_cuda(cuda)
        .unwrap();
    let oracle = device
        .contract(
            cuda,
            &id,
            &ContractSpec {
                lhs: &[0, 3],
                rhs: &[1, 0],
                codomain: &[0, 1],
                domain: &[2],
            },
        )
        .unwrap();
    assert_same(
        &format!("{what}: trace = identity contraction"),
        &download(cuda, &got),
        &download(cuda, &oracle),
        terms,
    );

    let (alpha, beta) = (D::from_real(0.7), D::from_real(-1.3));
    let mut host = host.scale(cpu, D::from_real(0.5)).unwrap();
    let mut got = host.to_cuda(cuda).unwrap();
    t.trace_pairs_into(cpu, &[(0, 3)], Dest::scaled(&mut host, alpha, beta))
        .unwrap();
    on_device(what, || {
        device
            .trace_pairs_into(cuda, &[(0, 3)], Dest::scaled(&mut got, alpha, beta))
            .unwrap()
    });
    assert_same(
        &format!("{what}: trace_pairs_into"),
        &download(cuda, &got),
        &host,
        terms,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_traces_match_the_identity_contraction_and_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    traces::<f64>(cpu, cuda, "SU(3) f64");
    traces::<Complex64>(cpu, cuda, "SU(3) c64");
}

fn elementwise_and_reductions<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let x = rank4::<D>(cpu, &runtime, 13);
    let y = rank4::<D>(cpu, &runtime, 14);
    let terms = x.dense_data().unwrap().len();
    let (dx, dy) = (x.to_cuda(cuda).unwrap(), y.to_cuda(cuda).unwrap());
    let (a, b) = (D::from_real(0.7), D::from_real(-1.3));

    let got = on_device(what, || dx.axpby(cuda, a, &dy, b).unwrap());
    let got = download(cuda, &got);
    let want: Vec<D> = x
        .dense_data()
        .unwrap()
        .iter()
        .zip(y.dense_data().unwrap())
        .map(|(&x, &y)| a * x + b * y)
        .collect();
    numerics::assert_slices_close(
        &format!("{what}: axpby"),
        got.dense_data().unwrap(),
        &want,
        2,
    );
    assert_same(
        &format!("{what}: axpby"),
        &got,
        &x.axpby(cpu, a, &y, b).unwrap(),
        2,
    );
    let got = dx.scale(cuda, a).unwrap();
    let got = download(cuda, &got);
    assert_same(
        &format!("{what}: scale"),
        &got,
        &x.scale(cpu, a).unwrap(),
        1,
    );
    let zeros = dx.zeros_like(cuda).unwrap();
    let zeros = download(cuda, &zeros);
    assert!(zeros
        .dense_data()
        .unwrap()
        .iter()
        .all(|v| v.wide().norm() == 0.0));
    let mut into = dy.scale(cuda, D::from_real(1.0)).unwrap();
    dx.axpby_into(cuda, Dest::scaled(&mut into, a, b)).unwrap();
    numerics::assert_slices_close(
        &format!("{what}: axpby_into"),
        download(cuda, &into).dense_data().unwrap(),
        &want,
        2,
    );
    // A lazy-adjoint operand reads through its parent.
    let host = x.adjoint(cpu).unwrap().scale(cpu, a).unwrap();
    let got = dx.adjoint(cuda).unwrap().scale(cuda, a).unwrap();
    let got = got.materialize(cuda).unwrap();
    assert_same(
        &format!("{what}: lazy-adjoint scale"),
        &download(cuda, &got),
        &host.materialize(cpu).unwrap(),
        1,
    );

    // Σ_c dim(c) ⟨x_c, y_c⟩, dim(p, q) = (p + 1)(q + 1)(p + q + 2) / 2.
    let (weighted, magnitude) = coupled_blocks(&x).iter().zip(coupled_blocks(&y)).fold(
        (Complex64::new(0.0, 0.0), 0.0),
        |(total, magnitude), ((sector, .., l), (other, .., r))| {
            assert_eq!(sector, &other);
            let dim = crate::su3::su3_dim(sector);
            l.iter().zip(&r).fold((total, magnitude), |(t, m), (l, r)| {
                let term = l.wide().conj() * r.wide() * dim;
                (t + term, m + term.norm())
            })
        },
    );
    let got = dx.inner(cuda, &dy).unwrap();
    // `inner` narrows to `D`, so the bound is `D`'s.
    let error = (got.wide() - weighted).norm();
    let bound = numerics::tolerance::<D>(terms, magnitude);
    assert!(
        error <= bound,
        "{what}: inner {got:?} vs {weighted} ({error:e} > {bound:e})"
    );
    numerics::assert_close(
        &format!("{what}: inner vs Host"),
        got,
        x.inner(cpu, &y).unwrap(),
        terms,
    );
    let norm = dx.norm(cuda, 2.0).unwrap();
    let want = coupled_blocks(&x)
        .iter()
        .fold(0.0, |total, (sector, .., l)| {
            total + crate::su3::su3_dim(sector) * l.iter().map(|v| v.wide().norm_sqr()).sum::<f64>()
        });
    assert!(
        (norm - want.sqrt()).abs() <= numerics::tolerance::<D>(terms, want.sqrt()),
        "{what}: norm {norm} vs {}",
        want.sqrt()
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_elementwise_and_dim_weighted_reductions() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    elementwise_and_reductions::<f64>(cpu, cuda, "SU(3) f64");
    elementwise_and_reductions::<Complex64>(cpu, cuda, "SU(3) c64");
    elementwise_and_reductions::<f32>(cpu, cuda, "SU(3) f32");
}

fn materialize<D: Payload>(cpu: &mut dyn Engine, cuda: &mut dyn Engine, what: &str) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, 17);
    let device = t.to_cuda(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    let got = on_device(what, || lazy.materialize(cuda).unwrap());
    let got = download(cuda, &got);
    let host = t.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    assert_same(&format!("{what}: materialize"), &got, &host, 1);
    // block(t†, c) = block(t, c)ᴴ.
    let parent = coupled_blocks(&t);
    for (sector, rows, cols, data) in coupled_blocks(&got) {
        let (_, p_rows, p_cols, p) = parent.iter().find(|(s, ..)| *s == sector).unwrap();
        let want: Vec<D> = (0..rows * cols)
            .map(|index| {
                let (i, j) = (index % rows, index / rows);
                p[j + p_rows * i].conj()
            })
            .collect();
        assert_eq!((rows, cols), (*p_cols, *p_rows), "{what}: adjoint shape");
        numerics::assert_slices_close(&format!("{what}: adjoint({sector:?})"), &data, &want, 1);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_materialize_matches_the_conjugate_transpose() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    materialize::<f64>(cpu, cuda, "SU(3) f64");
    materialize::<Complex64>(cpu, cuda, "SU(3) c64");
}
