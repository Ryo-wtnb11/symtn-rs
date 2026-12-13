//! Real-device gates for checked-Generic Lie rules (`LieGroupFusionRule`) on
//! CUDA: transforms, contraction, trace, elementwise, inner/norm,
//! materialize and the compact factorizations (QR, SVD, Hermitian eigh) for
//! every group of `lie_groups::device_matrix` (SU(3), SU(4), Sp(4), G2,
//! SU(2)×U(1), SU(3)×U(1)), each fixture holding an outer-multiplicity
//! vertex where its group has one; on SU(3) also the fermionic twist and the
//! truncation composition; and recoupling blocks beyond the 33 trees the
//! device route prices were fitted on, and wider than the move kernel's
//! radix, on every route.
//!
//! Every case checks the device against the Host result of the same public
//! call. The Host checked path has its own oracles
//! (`checked_core_region_oracle.rs`, `checked_generic_trace_oracle.rs`,
//! `checked_generic_facade/transforms.rs`). Each family here also has an
//! inline oracle that shares no staging code with either engine: an inverse
//! round trip, a per-coupled-sector block product, the identity contraction
//! of a trace, the elementwise `a·x + b·y`, `Σ_c dim(c)⟨x_c, y_c⟩`, the
//! conjugate-transposed adjoint block, and per coupled block the
//! factorization laws (reconstruction, orthogonality, triangularity, the
//! gauge rule, `eig(a a†) = svd(a)²`) and the `dim`-weighted truncation
//! error, with `dim` the group's irrep dimension from fusion-symbols.
//!
//! Run with `cargo test -p symtn --no-default-features --features
//! cuda,cpu-faer,cgc-gen --test integration typed_cuda_checked_generic:: --
//! --ignored --test-threads=1` on a CUDA host.

#![cfg(all(feature = "cuda", feature = "cgc-gen"))]

use std::sync::Arc;

use crate::lie_groups::{self, LieLeg};
use crate::numerics::{self, Numeric};
use fusion_symbols::category::FusionCategory;
use num_complex::{Complex32, Complex64};
use symtn::expert::cuda_transfer_stats;
use symtn::sector::TypedSectorAdmission;
use symtn::sector::{
    CheckedGenericAdmissionMode, FermionParityFusionRule, FermionParityIrrep, GroupId,
    LieGroupFusionRule, LieIrrep, ProductFusionRule, ProductSector,
};
use symtn::typed::{
    CheckedGenericPlanError, ContractSpec, CudaFactorizationPayload, CudaPayload, CudaStorage,
    Dest, Direction, Eigh, Engine, FacadeError, FactorizationScalar, GenericTensorError,
    GradedSpace, HermitianTol, Qr, Runtime, SpectrumMagnitude, Svd, TensorMap, TensorScalar,
    Truncation, TypedTensorModeDispatch,
};

type Lie = LieGroupFusionRule;
type Host<D> = TensorMap<Lie, D>;
type Device<D> = TensorMap<Lie, D, CudaStorage<D>>;

trait Payload: TensorScalar + CudaPayload + Numeric + crate::common::Payload {}
impl<D: TensorScalar + CudaPayload + Numeric + crate::common::Payload> Payload for D {}

fn su_irrep(labels: &[i64]) -> LieIrrep {
    fusion_symbols::lie::LieGroup::new(fusion_symbols::lie::GroupId::su(3).unwrap())
        .unwrap()
        .irrep(labels)
        .unwrap()
}

/// `t : V ⊗ V ⊗ V' ← V`, `V' = V.dual()`.
fn rank4<D: Payload>(
    cpu: &mut dyn Engine,
    runtime: &Runtime,
    v: &GradedSpace<Lie>,
    seed: u64,
) -> Host<D> {
    let vd = v.dual().unwrap();
    TensorMap::rand_with_seed(cpu, runtime, [v, v, &vd], [v], seed).unwrap()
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

/// [`assert_has_second_vertex`] where the group of `g` has an outer
/// multiplicity.
fn assert_multiplicity<D: Payload>(g: &LieLeg, t: &Host<D>, what: &str) {
    if g.multiplicity {
        assert_has_second_vertex(t, what);
    }
}

/// The quantum dimension of `sector` in the group of `space`.
fn dim(space: &GradedSpace<Lie>, sector: &LieIrrep) -> f64 {
    space.provider().category().dim(sector)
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

fn download<D: Payload>(t: &Device<D>) -> Host<D> {
    t.place(&mut symtn::typed::CpuEngine::serial()).unwrap()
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

fn transforms<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, &g.leg, 3);
    assert_multiplicity(g, &t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.place(cuda).unwrap();

    let host = t.permute(cpu, &[3, 0], &[2, 1]).unwrap();
    let got = on_device(what, || device.permute(cuda, &[3, 0], &[2, 1]).unwrap());
    assert_same(&format!("{what}: permute"), &download(&got), &host, terms);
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
    assert_same(&format!("{what}: round trip"), &download(&back), &t, terms);
    let (moved, kept) = (got.norm(cuda, 2.0).unwrap(), t.norm(cpu, 2.0).unwrap());
    assert!(
        (moved - kept).abs() <= numerics::tolerance::<D>(terms, kept),
        "{what}: permute keeps the norm, {moved} vs {kept}"
    );

    let host = t.braid(cpu, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap();
    let got = device.braid(cuda, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap();
    assert_same(&format!("{what}: braid"), &download(&got), &host, terms);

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
        &download(&got),
        &host,
        terms,
    );

    // TensorKit's full planar rotation `transpose(t)`.
    let host = t.transpose(cpu, &[3], &[2, 1, 0]).unwrap();
    let got = device.transpose(cuda, &[3], &[2, 1, 0]).unwrap();
    assert_same(&format!("{what}: transpose"), &download(&got), &host, terms);

    for split in 0..=4 {
        let host = t.repartition(cpu, split).unwrap();
        let got = device.repartition(cuda, split).unwrap();
        assert_same(
            &format!("{what}: repartition {split}"),
            &download(&got),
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
    let mut got = host.place(cuda).unwrap();
    t.permute_into(cpu, &[3, 0], &[2, 1], Dest::scaled(&mut host, alpha, beta))
        .unwrap();
    on_device(what, || {
        device
            .permute_into(cuda, &[3, 0], &[2, 1], Dest::scaled(&mut got, alpha, beta))
            .unwrap()
    });
    assert_same(
        &format!("{what}: permute_into"),
        &download(&got),
        &host,
        terms,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_lie_transforms_match_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        transforms::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        transforms::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
        transforms::<f32>(cpu, cuda, &g, &format!("{} f32", g.name));
        transforms::<num_complex::Complex32>(cpu, cuda, &g, &format!("{} c32", g.name));
    }
}

/// Trees of the largest fusion block of `t`: the subblocks sharing their
/// uncoupled sectors, which one recoupling matrix mixes.
fn largest_fusion_block<D: Payload>(t: &Host<D>) -> usize {
    let mut blocks = std::collections::HashMap::<String, usize>::new();
    for index in 0..t.subblock_count() {
        let trees = t.subblock_fusion_trees(index).unwrap();
        let key = format!(
            "{:?}|{:?}",
            trees.codomain_uncoupled(),
            trees.domain_uncoupled()
        );
        *blocks.entry(key).or_default() += 1;
    }
    blocks.into_values().max().unwrap_or(0)
}

/// Permutes `t` to `(0, 2 | 1, 3)` on every recoupling route against the
/// Host. Blocks of more than 100 trees² are buffered on the mixed route.
fn recoupling_routes<D: Payload>(cpu: &mut dyn Engine, t: &Host<D>, what: &str) {
    let terms = t.dense_data().unwrap().len();
    let host = t.permute(cpu, &[0, 2], &[1, 3]).unwrap();
    let mut all_buffered = None;
    for (route, costs) in crate::common::recoupling_routes(100.0) {
        let cuda = &mut crate::common::routed_cuda_engine(costs);
        let device = t.place(cuda).unwrap();
        let before = cuda_transfer_stats().gemm_calls;
        let got = on_device(what, || device.permute(cuda, &[0, 2], &[1, 3]).unwrap());
        let gemms = cuda_transfer_stats().gemm_calls - before;
        crate::common::assert_recoupling_route(what, route, gemms, all_buffered);
        if route == "all buffered" {
            all_buffered = Some(gemms);
        }
        assert_same(
            &format!("{what}, {route}: permute"),
            &download(&got),
            &host,
            terms,
        );
    }
}

/// `V ⊗ V ← V ⊗ V` over the irreps `dynkin` of `group`, degeneracy one.
fn square<D: Payload>(cpu: &mut dyn Engine, group: GroupId, dynkin: &[&[i64]]) -> Host<D> {
    let rule = Arc::new(Lie::new(group).unwrap());
    let sectors: Vec<_> = dynkin
        .iter()
        .map(|labels| (rule.category().irrep(labels).unwrap(), 1))
        .collect();
    let v = GradedSpace::try_new(rule, sectors).unwrap();
    Host::<D>::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 5).unwrap()
}

fn su3_recoupling<D: Payload>(cpu: &mut dyn Engine, what: &str) {
    // `{8, 27}` legs: `27 ⊗ 27` holds 13 irreps with multiplicities up to 3,
    // so the fusion block of four 27s has Σ N_c² = 33 trees per side, and the
    // octet's `8 ⊗ 8 → 8` twice gives μ = 2 vertices.
    let t = square::<D>(cpu, GroupId::su(3).unwrap(), &[&[1, 1], &[2, 2]]);
    assert_has_second_vertex(&t, what);
    assert_eq!(largest_fusion_block(&t), 33, "{what}: the 27⁴ fusion block");
    recoupling_routes(cpu, &t, what);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_recoupling_matches_the_host_on_every_route() {
    // What: recoupling blocks of up to 33 trees with μ = 2 vertices,
    // recoupled in the kernel, through the GEMM route, and both in one
    // replay, match the Host in every dtype.
    let cpu = &mut symtn::typed::CpuEngine::serial();
    su3_recoupling::<f64>(cpu, "SU(3) {8, 27} f64");
    su3_recoupling::<Complex64>(cpu, "SU(3) {8, 27} c64");
    su3_recoupling::<f32>(cpu, "SU(3) {8, 27} f32");
    su3_recoupling::<num_complex::Complex32>(cpu, "SU(3) {8, 27} c32");
}

fn su4_large_recoupling<D: Payload>(cpu: &mut dyn Engine, what: &str) {
    // `{15, 64}` legs: the fusion block of four 64s has 72 trees per side,
    // past the 33 of the SU(2)/SU(3) blocks the device route prices were
    // fitted on, with vertices up to μ = 4; the blocks holding 15s are
    // smaller, so the mixed route splits them.
    let t = square::<D>(cpu, GroupId::su(4).unwrap(), &[&[1, 0, 1], &[1, 1, 1]]);
    assert_has_second_vertex(&t, what);
    let trees = largest_fusion_block(&t);
    assert!(trees > 33, "{what}: a block of {trees} trees");
    recoupling_routes(cpu, &t, what);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su4_blocks_beyond_33_trees_match_the_host_on_every_route() {
    // What: recoupling blocks larger than the device prices were fitted on
    // run in the kernel, through the GEMM route and both in one replay, and
    // match the Host in every dtype.
    let cpu = &mut symtn::typed::CpuEngine::serial();
    su4_large_recoupling::<f64>(cpu, "SU(4) {15, 64} f64");
    su4_large_recoupling::<Complex64>(cpu, "SU(4) {15, 64} c64");
    su4_large_recoupling::<f32>(cpu, "SU(4) {15, 64} f32");
    su4_large_recoupling::<num_complex::Complex32>(cpu, "SU(4) {15, 64} c32");
}

fn wide_recoupling<D: Payload>(cpu: &mut dyn Engine, what: &str) {
    // SU(4): `4 ⊗ 4̄` on each side and seventeen trivial legs of degeneracy
    // two. Pairing the 4s across the sides recouples `(4 4̄)(4 4̄)` into
    // `(4 4̄)(4̄ 4)`, a two-tree block on each side, and reversing the
    // trivial legs leaves seventeen axes no neighbour fuses with: more than
    // the move kernel indexes, so the block is buffered on every route.
    let rule = Arc::new(Lie::new(GroupId::su(4).unwrap()).unwrap());
    let space = |labels: &[i64], degeneracy| {
        let irrep = rule.category().irrep(labels).unwrap();
        GradedSpace::try_new(Arc::clone(&rule), [(irrep, degeneracy)]).unwrap()
    };
    let (four, trivial) = (space(&[1, 0, 0], 1), space(&[0, 0, 0], 2));
    let four_bar = four.dual().unwrap();
    let codomain = [&four, &four_bar].into_iter().chain([&trivial; 9]);
    let domain = [&four, &four_bar].into_iter().chain([&trivial; 8]);
    let t = Host::<D>::rand_with_seed(cpu, &Runtime::new(), codomain, domain, 5).unwrap();
    let codomain_axes: Vec<usize> = [0, 11].into_iter().chain((13..=20).rev()).collect();
    let domain_axes: Vec<usize> = [1, 12].into_iter().chain((2..=10).rev()).collect();
    let terms = t.dense_data().unwrap().len();
    let host = t.permute(cpu, &codomain_axes, &domain_axes).unwrap();
    let mut submitted = Vec::new();
    for (route, costs) in crate::common::recoupling_routes(100.0) {
        let cuda = &mut crate::common::routed_cuda_engine(costs);
        let device = t.place(cuda).unwrap();
        let before = cuda_transfer_stats().gemm_calls;
        let got = on_device(what, || {
            device.permute(cuda, &codomain_axes, &domain_axes).unwrap()
        });
        submitted.push(cuda_transfer_stats().gemm_calls - before);
        assert_same(
            &format!("{what}, {route}: permute"),
            &download(&got),
            &host,
            terms,
        );
    }
    assert!(
        submitted[0] > 0 && submitted.iter().all(|&gemms| gemms == submitted[0]),
        "{what}: every route buffers the block, GEMMs {submitted:?}"
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_block_wider_than_the_kernel_radix_is_buffered_on_every_route() {
    // What: a recoupling block with more unfusable axes than the move
    // kernel indexes takes the GEMM route whatever the prices say, and
    // matches the Host.
    let cpu = &mut symtn::typed::CpuEngine::serial();
    wide_recoupling::<f64>(cpu, "SU(4) rank 21 f64");
    wide_recoupling::<Complex64>(cpu, "SU(4) rank 21 c64");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_operations_refuse_a_cpu_engine() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let t = rank4::<f64>(cpu, &Runtime::new(), &lie_groups::su3().leg, 3);
    let device = t.place(cuda).unwrap();
    assert!(device.permute(cpu, &[3, 0], &[2, 1]).is_err());
    // The factorizations' own admission, on the current split (no transform
    // runs first): an engine refusal, so a facade error as for every device
    // op, not a factor-plan error.
    let refused = |result: Result<(), GenericTensorError<_>>| {
        assert!(
            matches!(result, Err(GenericTensorError::Facade(_))),
            "{result:?}"
        );
    };
    refused(device.svd_compact(cpu, &[0, 1, 2], &[3]).map(drop));
    refused(device.qr_compact(cpu, &[0, 1, 2], &[3]).map(drop));
    let v = lie_groups::su3().leg;
    let square = TensorMap::<Lie, f64>::rand_with_seed(cpu, &Runtime::new(), [&v], [&v], 5)
        .unwrap()
        .place(cuda)
        .unwrap();
    refused(
        square
            .eigh_full(cpu, &[0], &[1], HermitianTol::DEFAULT)
            .map(drop),
    );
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
fn fermion_twist_and_braid<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    what: &str,
) {
    let runtime = Runtime::new();
    let v = fermion_leg();
    let vd = v.dual().unwrap();
    let t = TensorMap::<FermionSu3, D>::rand_with_seed(cpu, &runtime, [&v, &v], [&vd], 5).unwrap();
    assert_has_second_vertex(&t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.place(cuda).unwrap();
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
        &got.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
        &host,
    );
    // Hand oracle: θ = (−1)^p per twisted leg of fZ2 parity p (SU(3) θ = 1),
    // so each subblock is the source block times (−1)^(p₀ + p₂).
    let got = got.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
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
    let got = got.place(cuda).unwrap();
    let twice = got.twist(cuda, &[0, 2], Direction::Forward).unwrap();
    close(
        &format!("{what}: θ² = 1"),
        &twice.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
        &t,
    );

    let host = t.braid(cpu, &[1, 0], &[2], &[0, 1, 2]).unwrap();
    let got = device.braid(cuda, &[1, 0], &[2], &[0, 1, 2]).unwrap();
    close(
        &format!("{what}: fermionic braid"),
        &got.place(&mut symtn::typed::CpuEngine::serial()).unwrap(),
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
    let dy = y.place(cuda).unwrap();
    let got = on_device(what, || device.contract(cuda, &dy, &spec).unwrap());
    let got = got.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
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

fn contractions<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let v = &g.leg;
    let vd = v.dual().unwrap();
    let a = Host::<D>::rand_with_seed(cpu, &runtime, [v, v], [v, v], 7).unwrap();
    let b = Host::<D>::rand_with_seed(cpu, &runtime, [v, v], [v, &vd], 8).unwrap();
    assert_multiplicity(g, &a, what);
    let (da, db) = (a.place(cuda).unwrap(), b.place(cuda).unwrap());
    // The longest sum: the widest coupled block of `a` (its domain dimension).
    let inner = coupled_blocks(&a)
        .iter()
        .map(|(_, _, cols, _)| *cols)
        .max()
        .unwrap();

    // Block-product oracle: block(A ∘ B, c) = block(A, c) · block(B, c).
    let got = on_device(what, || da.compose(cuda, &db).unwrap());
    let got = download(&got);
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
        &download(&got),
        &a.adjoint(cpu).unwrap().compose(cpu, &b).unwrap(),
        inner,
    );

    // A contraction whose operands need source transforms with Multi blocks.
    let t = rank4::<D>(cpu, &runtime, &g.leg, 9);
    let dt = t.place(cuda).unwrap();
    let spec = ContractSpec {
        lhs: &[0, 3],
        rhs: &[2, 0],
        codomain: &[0, 2],
        domain: &[1, 3],
    };
    let host = t.contract(cpu, &a, &spec).unwrap();
    let got = on_device(what, || dt.contract(cuda, &da, &spec).unwrap());
    assert_same(&format!("{what}: contract"), &download(&got), &host, inner);

    let a_adjoint = a.adjoint(cpu).unwrap();
    let host_lazy = t.contract(cpu, &a_adjoint, &spec).unwrap();
    let got = on_device(what, || dt.contract(cuda, &lazy, &spec).unwrap());
    assert_same(
        &format!("{what}: lazy-adjoint contract"),
        &download(&got),
        &host_lazy,
        inner,
    );

    // The GEMM epilogue: a real and a complex `beta`, `alpha = 0` (no
    // operand read), and `beta = 0` over a NaN destination (never read).
    let filled = host.scale(cpu, D::from_real(0.5)).unwrap();
    let poisoned = host.scale(cpu, D::from_real(f64::NAN)).unwrap();
    let entry = <D as crate::common::Payload>::entry;
    for (label, alpha, beta, start) in [
        ("real beta", entry(0.7, 0.0), entry(-1.3, 0.0), &filled),
        ("complex beta", entry(0.7, 0.2), entry(0.25, -0.5), &filled),
        ("alpha 0", entry(0.0, 0.0), entry(-1.3, 0.4), &filled),
        (
            "beta 0, NaN destination",
            entry(0.7, -0.1),
            entry(0.0, 0.0),
            &poisoned,
        ),
    ] {
        let mut want = start.scale(cpu, D::from_real(1.0)).unwrap();
        t.contract_into(cpu, &a, &spec, Dest::scaled(&mut want, alpha, beta))
            .unwrap();
        let mut got = start.place(cuda).unwrap();
        on_device(what, || {
            dt.contract_into(cuda, &da, &spec, Dest::scaled(&mut got, alpha, beta))
                .unwrap()
        });
        assert_same(
            &format!("{what}: contract_into, {label}"),
            &download(&got),
            &want,
            inner,
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_lie_contractions_match_block_products_and_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        contractions::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        contractions::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
        contractions::<f32>(cpu, cuda, &g, &format!("{} f32", g.name));
        contractions::<Complex32>(cpu, cuda, &g, &format!("{} c32", g.name));
    }
}

fn traces<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let v = &g.leg;
    let t = Host::<D>::rand_with_seed(cpu, &runtime, [v, v, v], [v, v], 11).unwrap();
    assert_multiplicity(g, &t, what);
    let terms = t.dense_data().unwrap().len();
    let device = t.place(cuda).unwrap();

    let host = t.trace_pairs(cpu, &[(0, 3)]).unwrap();
    let got = on_device(what, || device.trace_pairs(cuda, &[(0, 3)]).unwrap());
    assert_same(&format!("{what}: trace"), &download(&got), &host, terms);

    // Tracing (0, 3) is contracting them with id(V ← V), on the device.
    let id = TensorMap::<_, D>::isomorphism(cpu, &runtime, [v], [v])
        .unwrap()
        .place(cuda)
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
        &download(&got),
        &download(&oracle),
        terms,
    );

    let (alpha, beta) = (D::from_real(0.7), D::from_real(-1.3));
    let mut host = host.scale(cpu, D::from_real(0.5)).unwrap();
    let mut got = host.place(cuda).unwrap();
    t.trace_pairs_into(cpu, &[(0, 3)], Dest::scaled(&mut host, alpha, beta))
        .unwrap();
    on_device(what, || {
        device
            .trace_pairs_into(cuda, &[(0, 3)], Dest::scaled(&mut got, alpha, beta))
            .unwrap()
    });
    assert_same(
        &format!("{what}: trace_pairs_into"),
        &download(&got),
        &host,
        terms,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_lie_traces_match_the_identity_contraction_and_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        traces::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        traces::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
    }
}

fn elementwise_and_reductions<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let x = rank4::<D>(cpu, &runtime, &g.leg, 13);
    let y = rank4::<D>(cpu, &runtime, &g.leg, 14);
    let terms = x.dense_data().unwrap().len();
    let (dx, dy) = (x.place(cuda).unwrap(), y.place(cuda).unwrap());
    let (a, b) = (D::from_real(0.7), D::from_real(-1.3));

    let got = on_device(what, || dx.axpby(cuda, a, &dy, b).unwrap());
    let got = download(&got);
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
    let got = download(&got);
    assert_same(
        &format!("{what}: scale"),
        &got,
        &x.scale(cpu, a).unwrap(),
        1,
    );
    let zeros = dx.zeros_like(cuda).unwrap();
    let zeros = download(&zeros);
    assert!(zeros
        .dense_data()
        .unwrap()
        .iter()
        .all(|v| v.wide().norm() == 0.0));
    let mut into = dy.scale(cuda, D::from_real(1.0)).unwrap();
    dx.axpby_into(cuda, Dest::scaled(&mut into, a, b)).unwrap();
    numerics::assert_slices_close(
        &format!("{what}: axpby_into"),
        download(&into).dense_data().unwrap(),
        &want,
        2,
    );
    // A lazy-adjoint operand reads through its parent.
    let host = x.adjoint(cpu).unwrap().scale(cpu, a).unwrap();
    let got = dx.adjoint(cuda).unwrap().scale(cuda, a).unwrap();
    let got = got.materialize(cuda).unwrap();
    assert_same(
        &format!("{what}: lazy-adjoint scale"),
        &download(&got),
        &host.materialize(cpu).unwrap(),
        1,
    );

    // Σ_c dim(c) ⟨x_c, y_c⟩.
    let (weighted, magnitude) = coupled_blocks(&x).iter().zip(coupled_blocks(&y)).fold(
        (Complex64::new(0.0, 0.0), 0.0),
        |(total, magnitude), ((sector, .., l), (other, .., r))| {
            assert_eq!(sector, &other);
            let dim = dim(&g.leg, sector);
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
            total + dim(&g.leg, sector) * l.iter().map(|v| v.wide().norm_sqr()).sum::<f64>()
        });
    assert!(
        (norm - want.sqrt()).abs() <= numerics::tolerance::<D>(terms, want.sqrt()),
        "{what}: norm {norm} vs {}",
        want.sqrt()
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_lie_elementwise_and_dim_weighted_reductions() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        elementwise_and_reductions::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        elementwise_and_reductions::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
        elementwise_and_reductions::<f32>(cpu, cuda, &g, &format!("{} f32", g.name));
    }
}

fn materialize<D: Payload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, &g.leg, 17);
    let device = t.place(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    let got = on_device(what, || lazy.materialize(cuda).unwrap());
    let got = download(&got);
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
fn device_checked_lie_materialize_matches_the_conjugate_transpose() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        materialize::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        materialize::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
    }
}

/// Runs a device factorization that, as for every rule
/// (`typed_cuda_spectrum_download.rs`), sends no factor and no spectrum to
/// the Host: it downloads the one scalar of its finite-input scan
/// (`require_finite_cuda_input`) and, for an op whose small-block kernel
/// reports statuses (`reports_status`, SVD), the job table with those
/// statuses (`8·(4 + 10·J)` bytes for `J ≥ 1` jobs) exactly when the
/// call launched that kernel.
fn finite_scan_only<D, T>(what: &str, reports_status: bool, body: impl FnOnce() -> T) -> T {
    let before = cuda_transfer_stats();
    let value = body();
    let after = cuda_transfer_stats();
    let launched = after.small_factor_launches - before.small_factor_launches;
    let tables = if reports_status { launched } else { 0 };
    assert_eq!(
        after.d2h_calls - before.d2h_calls,
        1 + tables,
        "{what}: the scalar and {tables} status tables"
    );
    let bytes = after.d2h_bytes - before.d2h_bytes;
    let scalar = std::mem::size_of::<D>() as u64;
    if tables == 0 {
        assert!(bytes <= scalar, "{what}: the download is one scalar");
    } else {
        // Whatever the scalar's width (at most the payload's), the rest is
        // one table of `4 + 10·J` i64 words.
        let table = (0..=scalar)
            .filter_map(|width| bytes.checked_sub(width))
            .find(|table| table % 8 == 0 && table / 8 > 4 && (table / 8 - 4) % 10 == 0);
        assert!(
            table.is_some(),
            "{what}: {bytes} bytes are not one scalar and one status table"
        );
    }
    value
}

trait FactorPayload:
    Payload + CudaFactorizationPayload + FactorizationScalar + SpectrumMagnitude
{
}
impl<D: Payload + CudaFactorizationPayload + FactorizationScalar + SpectrumMagnitude> FactorPayload
    for D
{
}

/// A column-major `rows x cols` block, widened.
struct Block {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

impl Block {
    fn at(&self, row: usize, col: usize) -> Complex64 {
        self.data[row + self.rows * col]
    }

    fn adjoint(&self) -> Block {
        Block {
            rows: self.cols,
            cols: self.rows,
            data: (0..self.rows * self.cols)
                .map(|index| self.at(index / self.cols, index % self.cols).conj())
                .collect(),
        }
    }

    fn times(&self, other: &Block) -> Block {
        assert_eq!(self.cols, other.rows);
        let data = (0..self.rows * other.cols)
            .map(|index| {
                let (row, col) = (index % self.rows, index / self.rows);
                (0..self.cols)
                    .map(|k| self.at(row, k) * other.at(k, col))
                    .sum()
            })
            .collect();
        Block {
            rows: self.rows,
            cols: other.cols,
            data,
        }
    }

    fn identity(n: usize) -> Block {
        Block {
            rows: n,
            cols: n,
            data: (0..n * n)
                .map(|index| Complex64::new(f64::from(u8::from(index % n == index / n)), 0.0))
                .collect(),
        }
    }

    fn diagonal(&self) -> Vec<f64> {
        (0..self.rows.min(self.cols))
            .map(|index| self.at(index, index).re)
            .collect()
    }
}

/// Every coupled block of `t`, widened, keyed by coupled sector.
fn wide_blocks<D: Payload>(t: &Host<D>) -> Vec<(LieIrrep, Block)> {
    coupled_blocks(t)
        .into_iter()
        .map(|(sector, rows, cols, data)| {
            let data = data.into_iter().map(Numeric::wide).collect();
            (sector, Block { rows, cols, data })
        })
        .collect()
}

fn block_of<'a>(blocks: &'a [(LieIrrep, Block)], sector: &LieIrrep) -> &'a Block {
    &blocks.iter().find(|(s, _)| s == sector).unwrap().1
}

#[track_caller]
fn assert_block_close<D: Numeric>(what: &str, got: &Block, want: &Block, terms: usize) {
    assert_eq!(
        (got.rows, got.cols),
        (want.rows, want.cols),
        "{what}: shape"
    );
    let scale = want.data.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let bound = numerics::tolerance::<D>(terms, scale);
    for (index, (g, w)) in got.data.iter().zip(&want.data).enumerate() {
        let error = (g - w).norm();
        assert!(
            error <= bound,
            "{what}: entry {index} is {g} against {w} (error {error:e} > {bound:e})"
        );
    }
}

/// The gauge rule of every column of `factor`: its first largest-magnitude
/// entry is real and non-negative.
#[track_caller]
fn assert_column_gauge<D: Numeric>(what: &str, factor: &Block) {
    for col in 0..factor.cols {
        let column = (0..factor.rows).map(|row| factor.at(row, col));
        let pivot = column
            .clone()
            .reduce(|best, value| {
                if value.norm() > best.norm() {
                    value
                } else {
                    best
                }
            })
            .unwrap();
        let bound = numerics::tolerance::<D>(factor.rows, 1.0);
        assert!(
            pivot.im.abs() <= bound && pivot.re >= 0.0,
            "{what}: column {col} pivot {pivot}"
        );
    }
}

/// `Σ_c dim(c) ‖t_c‖²`.
fn weighted_norm_sqr<D: Payload>(t: &Host<D>) -> f64 {
    let space = &t.codomain()[0];
    wide_blocks(t)
        .iter()
        .map(|(sector, block)| {
            dim(space, sector) * block.data.iter().map(|v| v.norm_sqr()).sum::<f64>()
        })
        .sum()
}

fn factorizations<D: FactorPayload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, &g.leg, 23);
    assert_multiplicity(g, &t, what);
    let device = t.place(cuda).unwrap();
    // The matrix view the factorizations decompose, as an independent Host
    // reference for the per-block oracles.
    let a = t.permute(cpu, &[0, 1], &[2, 3]).unwrap();
    let source = wide_blocks(&a);
    let terms = source
        .iter()
        .map(|(_, b)| b.rows.max(b.cols))
        .max()
        .unwrap();

    // Compact SVD: a device repartition with Multi blocks, then one
    // factorization per coupled sector.
    let Svd { u, s, vh } = finite_scan_only::<D, _>(&format!("{what}: svd"), true, || {
        device.svd_compact(cuda, &[0, 1], &[2, 3]).unwrap()
    });
    let (u, s, vh) = (download(&u), download(&s), download(&vh));
    let host = t.svd_compact(cpu, &[0, 1], &[2, 3]).unwrap();
    for (got, want, name) in [(&u, &host.u, "u"), (&vh, &host.vh, "vh")] {
        assert_eq!(
            got.codomain(),
            want.codomain(),
            "{what}: svd {name} codomain"
        );
        assert_eq!(got.domain(), want.domain(), "{what}: svd {name} domain");
    }
    assert_eq!(s.domain(), host.s.domain(), "{what}: svd bond");
    let host_s = host.s.diagview(cpu).unwrap();
    for entry in s.diagview(cpu).unwrap() {
        let want = host_s.iter().find(|e| e.sector == entry.sector).unwrap();
        numerics::assert_slices_close(
            &format!("{what}: singular values {:?}", entry.sector),
            &entry.values,
            &want.values,
            terms,
        );
    }
    let (ub, sb, vb) = (wide_blocks(&u), wide_blocks(&s), wide_blocks(&vh));
    let mut weighted = 0.0;
    for (sector, a_c) in &source {
        let (u_c, s_c, v_c) = (
            block_of(&ub, sector),
            block_of(&sb, sector),
            block_of(&vb, sector),
        );
        let k = a_c.rows.min(a_c.cols);
        let sigma = s_c.diagonal();
        assert_eq!(sigma.len(), k, "{what}: rank of {sector:?}");
        assert!(
            sigma.windows(2).all(|pair| pair[0] >= pair[1]) && sigma[k - 1] >= 0.0,
            "{what}: {sector:?} singular values {sigma:?}"
        );
        weighted += dim(&g.leg, sector) * sigma.iter().map(|x| x * x).sum::<f64>();
        let case = format!("{what}: svd {sector:?}");
        assert_block_close::<D>(&case, &u_c.times(s_c).times(v_c), a_c, terms);
        assert_block_close::<D>(&case, &u_c.adjoint().times(u_c), &Block::identity(k), terms);
        assert_block_close::<D>(
            &case,
            &v_c.times(&v_c.adjoint()),
            &Block::identity(k),
            terms,
        );
        assert_column_gauge::<D>(&case, u_c);
    }
    // Every coupled sector of the source reaches the bond with its whole
    // spectrum (a dropped or extra sector breaks this sum).
    let want = weighted_norm_sqr(&a);
    assert!(
        (weighted - want).abs() <= numerics::tolerance::<D>(terms, want),
        "{what}: Σ dim(c) σ² = {weighted} vs ‖a‖² = {want}"
    );

    // Compact QR: positive diagonal.
    let Qr { q, r } = finite_scan_only::<D, _>(&format!("{what}: qr"), false, || {
        device.qr_compact(cuda, &[0, 1], &[2, 3]).unwrap()
    });
    let (q, r) = (download(&q), download(&r));
    let host = t.qr_compact(cpu, &[0, 1], &[2, 3]).unwrap();
    for (got, want, name) in [(&q, &host.q, "q"), (&r, &host.r, "r")] {
        assert_eq!(
            got.codomain(),
            want.codomain(),
            "{what}: qr {name} codomain"
        );
        assert_eq!(got.domain(), want.domain(), "{what}: qr {name} domain");
    }
    let (qb, rb) = (wide_blocks(&q), wide_blocks(&r));
    for (sector, a_c) in &source {
        let (q_c, r_c) = (block_of(&qb, sector), block_of(&rb, sector));
        let k = a_c.rows.min(a_c.cols);
        let case = format!("{what}: qr {sector:?}");
        assert_block_close::<D>(&case, &q_c.times(r_c), a_c, terms);
        assert_block_close::<D>(&case, &q_c.adjoint().times(q_c), &Block::identity(k), terms);
        for col in 0..r_c.cols {
            for row in 0..r_c.rows {
                let value = r_c.at(row, col);
                if row > col {
                    assert!(value.norm() == 0.0, "{case}: R({row}, {col}) = {value}");
                } else if row == col {
                    let bound = numerics::tolerance::<D>(terms, value.norm());
                    assert!(
                        value.im.abs() <= bound && value.re >= 0.0,
                        "{case}: R({row}, {row}) = {value}"
                    );
                }
            }
        }
    }

    // Hermitian eigh of h = a a†: the spectra reach the Host (with the
    // finite-input scan and the Hermiticity verdicts), the eigenvectors do
    // not; ascending, and eig(h)_c = σ(a)_c² padded with zeros.
    let a_adjoint = a.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    let h = a.compose(cpu, &a_adjoint).unwrap();
    let device_h = h.place(cuda).unwrap();
    let before = cuda_transfer_stats();
    let Eigh { d, v } = device_h
        .eigh_full(cuda, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    let downloaded = cuda_transfer_stats().d2h_bytes - before.d2h_bytes;
    let eigenvalues: usize = coupled_blocks(&h).iter().map(|(_, n, ..)| n).sum();
    let vectors = std::mem::size_of_val(h.dense_data().unwrap());
    assert!(
        (eigenvalues * std::mem::size_of::<f32>()) as u64 <= downloaded
            && downloaded < vectors as u64,
        "{what}: eigh downloads its spectra, not its eigenvectors ({downloaded} bytes)"
    );
    let (d, v) = (download(&d), download(&v));
    let host = h
        .eigh_full(cpu, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    assert_eq!(v.codomain(), host.v.codomain(), "{what}: eigh v codomain");
    assert_eq!(v.domain(), host.v.domain(), "{what}: eigh v domain");
    assert_eq!(d.domain(), host.d.domain(), "{what}: eigh bond");
    let (db, vb, hb) = (wide_blocks(&d), wide_blocks(&v), wide_blocks(&h));
    let host_vb = wide_blocks(&host.v);
    let scale = sb
        .iter()
        .flat_map(|(_, s)| s.diagonal())
        .fold(0.0, f64::max)
        .powi(2);
    for (sector, h_c) in &hb {
        let (d_c, v_c) = (block_of(&db, sector), block_of(&vb, sector));
        let lambda = d_c.diagonal();
        let n = h_c.rows;
        let case = format!("{what}: eigh {sector:?}");
        assert!(
            lambda.windows(2).all(|pair| pair[0] <= pair[1]),
            "{case}: ascending"
        );
        assert_block_close::<D>(&case, &h_c.times(v_c), &v_c.times(d_c), terms * terms);
        assert_block_close::<D>(&case, &v_c.adjoint().times(v_c), &Block::identity(n), terms);
        assert_column_gauge::<D>(&case, v_c);
        // Each eigenspace is compared with the Host through its projector,
        // which no phase or basis choice changes; a non-degenerate
        // eigenvector with a clear pivot also column by column, which pins
        // the gauge.
        let host_v = block_of(&host_vb, sector);
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && lambda[end] - lambda[end - 1] <= scale * 1e-6 {
                end += 1;
            }
            let gap = [
                start.checked_sub(1).map(|i| lambda[start] - lambda[i]),
                (end < n).then(|| lambda[end] - lambda[end - 1]),
            ]
            .into_iter()
            .flatten()
            .fold(f64::INFINITY, f64::min);
            let columns = |v: &Block| Block {
                rows: n,
                cols: end - start,
                data: v.data[start * n..end * n].to_vec(),
            };
            let projector = |v: &Block| {
                let v = columns(v);
                v.times(&v.adjoint())
            };
            let (got, want) = (projector(v_c), projector(host_v));
            let bound = numerics::tolerance::<D>(terms * terms, 1.0) * (scale / gap).max(1.0);
            for (g, w) in got.data.iter().zip(&want.data) {
                assert!(
                    (g - w).norm() <= bound,
                    "{case}: eigenspace {start}..{end} projector {g} vs Host {w} (> {bound:e})"
                );
            }
            let mut magnitudes: Vec<f64> = (0..n).map(|row| host_v.at(row, start).norm()).collect();
            magnitudes.sort_by(|a, b| b.total_cmp(a));
            if end - start == 1 && (n < 2 || magnitudes[0] - magnitudes[1] > bound) {
                for row in 0..n {
                    let (g, w) = (v_c.at(row, start), host_v.at(row, start));
                    assert!(
                        (g - w).norm() <= bound,
                        "{case}: eigenvector {start} row {row}: {g} vs Host {w} (> {bound:e})"
                    );
                }
            }
            start = end;
        }
        let mut want = vec![0.0; n];
        let sigma = block_of(&sb, sector).diagonal();
        for (slot, value) in want[n - sigma.len()..].iter_mut().zip(sigma.iter().rev()) {
            *slot = value * value;
        }
        for (got, want) in lambda.iter().zip(&want) {
            assert!(
                (got - want).abs() <= numerics::tolerance::<D>(terms * terms, scale),
                "{case}: λ {lambda:?} vs σ² {want:?}"
            );
        }
    }

    // A non-Hermitian input fails as on the Host.
    let v = &g.leg;
    let skew = TensorMap::<Lie, D>::rand_with_seed(cpu, &runtime, [v, v], [v, v], 29).unwrap();
    let host_error = skew
        .eigh_full(cpu, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap_err();
    let device_error = skew
        .place(cuda)
        .unwrap()
        .eigh_full(cuda, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap_err();
    assert!(
        matches!(
            device_error,
            GenericTensorError::Plan(CheckedGenericPlanError::Operation(_))
        ),
        "{what}: non-Hermitian eigh is a factor-plan error: {device_error:?}"
    );
    assert_eq!(
        format!("{device_error:?}"),
        format!("{host_error:?}"),
        "{what}: non-Hermitian eigh"
    );
}

fn truncation<D: FactorPayload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    g: &LieLeg,
    what: &str,
) {
    let runtime = Runtime::new();
    let t = rank4::<D>(cpu, &runtime, &g.leg, 31);
    let a = t.permute(cpu, &[0, 1], &[2, 3]).unwrap();
    let terms = a.dense_data().unwrap().len();
    let Svd { u, s, vh } = t
        .place(cuda)
        .unwrap()
        .svd_compact(cuda, &[0, 1], &[2, 3])
        .unwrap();
    let (u, s, vh) = (download(&u), download(&s), download(&vh));
    let host = t.svd_compact(cpu, &[0, 1], &[2, 3]).unwrap();
    let bond = s.domain()[0].clone();
    let spectra = s.diagview(cpu).unwrap();
    let rank = 7;
    for (truncation, by_rank) in [
        (Truncation::rank(rank), true),
        (Truncation::relative_error(0.3).unwrap(), false),
    ] {
        let case = format!("{what}: {truncation:?}");
        let found = bond.find_truncated(&spectra, &truncation).unwrap();
        let want = host.s.domain()[0]
            .find_truncated(&host.s.diagview(cpu).unwrap(), &truncation)
            .unwrap();
        let u_k = u
            .restrict_leg(cpu, &[(u.codomain_rank(), &found.selection)])
            .unwrap();
        let s_k = s
            .restrict_leg(cpu, &[(0, &found.selection), (1, &found.selection)])
            .unwrap();
        let vh_k = vh.restrict_leg(cpu, &[(0, &found.selection)]).unwrap();
        let host_s = host
            .s
            .restrict_leg(cpu, &[(0, &want.selection), (1, &want.selection)])
            .unwrap();
        assert_eq!(s_k.domain(), host_s.domain(), "{case}: kept bond");
        assert!(
            !s_k.domain()[0].sectors().unwrap().is_empty() && s_k.domain() != s.domain(),
            "{case}: the policy must truncate"
        );
        // ‖a − u_k s_k vh_k‖² = Σ_c dim(c) Σ_discarded σ² = error².
        let kept = s_k.diagview(cpu).unwrap();
        if by_rank {
            // TensorKit `findtruncated(::TruncationByOrder)`: cumulative
            // `dim(c)` of the kept values within the rank.
            let weighted: f64 = kept
                .iter()
                .map(|entry| dim(&g.leg, &entry.sector) * entry.values.len() as f64)
                .sum();
            assert!(weighted <= rank as f64, "{case}: Σ dim(c) k_c = {weighted}");
        }
        let discarded: f64 = spectra
            .iter()
            .map(|entry| {
                let kept = kept
                    .iter()
                    .find(|k| k.sector == entry.sector)
                    .map_or(0, |k| k.values.len());
                dim(&g.leg, &entry.sector)
                    * entry.values[kept..]
                        .iter()
                        .map(|v| v.wide().norm_sqr())
                        .sum::<f64>()
            })
            .sum();
        let s_vh = s_k.compose(cpu, &vh_k).unwrap();
        let product = u_k.compose(cpu, &s_vh).unwrap();
        let residual = a
            .axpby(cpu, D::from_real(1.0), &product, D::from_real(-1.0))
            .unwrap();
        let scale = weighted_norm_sqr(&a);
        for (got, name) in [
            (weighted_norm_sqr(&residual), "residual"),
            (found.error * found.error, "error"),
        ] {
            assert!(
                (got - discarded).abs() <= numerics::tolerance::<D>(terms, scale),
                "{case}: {name}² {got} vs Σ dim(c) σ²_discarded {discarded}"
            );
        }
        assert!(
            (found.error - want.error).abs() <= numerics::tolerance::<D>(terms, scale.sqrt()),
            "{case}: error vs Host"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_lie_factorizations_obey_the_laws_and_match_the_host() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for g in lie_groups::device_matrix() {
        factorizations::<f64>(cpu, cuda, &g, &format!("{} f64", g.name));
        factorizations::<Complex64>(cpu, cuda, &g, &format!("{} c64", g.name));
        factorizations::<f32>(cpu, cuda, &g, &format!("{} f32", g.name));
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_checked_su3_truncated_svd_matches_the_dim_weighted_error() {
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let su3 = lie_groups::su3();
    truncation::<f64>(cpu, cuda, &su3, "SU(3) f64");
    truncation::<Complex64>(cpu, cuda, &su3, "SU(3) c64");
}
