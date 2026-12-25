//! Device twins of the `f64`/`Complex64` device *factorization* suites, run at
//! every admitted device payload.
//!
//! Each gate is one generic body instantiated for the dtypes the marker under
//! test admits, so the double-precision instantiation is the control: a helper
//! that silently did nothing would fail against `f64` first.
//!
//! **Oracle.** The host factorization of the *same tensor at the same payload
//! dtype*, read through gauge-independent identities — reconstruction,
//! isometry, the spectrum, the positive-diagonal gauge. Device `svd_compact`
//! and `eigh_full` apply the Host's largest-entry gauge, but a factor of a
//! degenerate spectrum is still basis-dependent, so `u`, `vh` and the
//! eigenvectors are compared here only through those identities (their
//! gauge against the Host is gated in `representation_gates/cuda_factorize.rs`);
//! `qr_compact` is unique under its positive-diagonal gauge, so its factors
//! are compared pointwise. The host single-precision factorization semantics
//! themselves are gated independently by
//! `symtn/tests/single_precision_factorizations.rs`.
//!
//! **Tolerance.** `K * sqrt(n) * eps(real(D)) * scale * kappa`, with `K` the
//! constant of the shared single-precision oracle module, `n` the number of
//! payload entries the kernel sums over, `scale` stated per identity, and
//! `kappa = sigma_max / sigma_min` **measured from the double-precision
//! spectrum of the same fixture** — the same conditioning factor the host
//! suite uses. `eps` is the payload's own, so the `f64` instantiation is a
//! real control and not a vacuously loose one. No absolute platform constant
//! appears anywhere in this file.
//!
//! Fixture entries are dyadic rationals, so every fixture is exactly
//! representable in `f32` and the double-precision twin that measures `kappa`
//! holds exactly the widening of it.
//!
//! Run with `cargo test -p symtn --features cuda,cpu-faer --test \
//! integration typed_cuda_single_precision_factorizations:: -- --ignored --test-threads=1`
//! on a CUDA host. Transfer counter snapshots are thread-local.

#![cfg(feature = "cuda")]

use crate::legs::u1_leg;
use crate::report;
use report::Report;
use symtn::sector::charge;

use std::sync::Arc;
use symtn::HermitianTol;

use num_complex::{Complex32, Complex64};

use symtn::bounds::{AdvancedLinalgScalar, CudaFactorizationPayload, CudaScalar, FactorScalar};
use symtn::expert::cuda_transfer_stats;
use symtn::sector::U1FusionRule;
use symtn::sector::U1Irrep;
use symtn::{
    CudaStorage, Eigh, Error, GradedSpace, Qr, StackedTensorMap, Svd, TensorMap, Truncation,
};

use crate::common;

use crate::numerics;
use crate::single_precision_oracle;

use common::{DevicePayload, DeviceRule};
use single_precision_oracle::{fermion_su2_leg_with, K};

use crate::fixtures;

use fixtures::{codomain_axes, domain_axes};

use crate::legs::su2_leg_2_2;

// ---------------------------------------------------------------------------
// Payload markers
// ---------------------------------------------------------------------------

/// A device payload admitted to the device factorization family.
trait FactorPayload:
    DevicePayload + CudaFactorizationPayload + FactorScalar<Real: common::Payload>
{
}
impl<D> FactorPayload for D where
    D: DevicePayload + CudaFactorizationPayload + FactorScalar<Real: common::Payload>
{
}

// ---------------------------------------------------------------------------
// Tolerances
// ---------------------------------------------------------------------------

/// `K * sqrt(terms) * eps(real(D)) * max(scale, 1) * kappa`.
fn tolerance<D: DevicePayload>(terms: usize, scale: f64, kappa: f64) -> f64 {
    K * (terms as f64).sqrt() * D::EPS * scale.max(1.0) * kappa
}

/// `||actual - expected||` over the whole tensor, against an absolute bound.
fn assert_residual<R, D>(
    engine: &mut dyn symtn::Engine,
    actual: &TensorMap<R, D>,
    expected: &TensorMap<R, D>,
    bound: f64,
    what: &str,
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let residual = actual
        .axpby(engine, D::entry(1.0, 0.0), expected, D::entry(-1.0, 0.0))
        .unwrap()
        .norm(engine)
        .map(Into::<f64>::into)
        .unwrap();
    assert!(
        residual <= bound,
        "{what} [{}]: residual {residual:e} exceeds bound {bound:e}",
        D::NAME
    );
}

/// Block geometry and fusion trees, which the device must reproduce exactly.
type Structure<S> = Vec<(symtn::BlockFusionTrees<S>, Vec<usize>, Vec<usize>, usize)>;

fn structure<R, D>(tensor: &TensorMap<R, D>) -> Structure<<R as symtn::sector::SectorCodec>::Sector>
where
    R: DeviceRule,
    D: symtn::bounds::TensorScalar,
{
    (0..tensor.subblock_count())
        .map(|index| {
            let block = tensor.subblock(index).unwrap();
            (
                tensor.subblock_fusion_trees(index).unwrap(),
                block.shape().to_vec(),
                block.strides().to_vec(),
                block.offset(),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Well-separated, distinct, positive: the default fixture diagonal.
const POSITIVE: [f64; 4] = [8.0, 4.0, 2.0, 1.0];

/// Eigenvalues of both signs whose *magnitudes* are not in the order the
/// values are, so an ascending `lambda` order (symtn's contract, cuSOLVER's
/// own) and the former `|lambda|`-descending one disagree.
const INDEFINITE: [f64; 4] = [3.0, -1.0, 2.0, -4.0];

/// A well-separated diagonal with a small constant off-diagonal: distinct
/// singular values, Hermitian for a square block, and every value dyadic.
fn fixture_parts(diagonal: &[f64; 4], row: usize, col: usize) -> (f64, f64) {
    match row.cmp(&col) {
        std::cmp::Ordering::Equal => (diagonal[row % 4], 0.0),
        std::cmp::Ordering::Less => (0.25, 0.125),
        std::cmp::Ordering::Greater => (0.25, -0.125),
    }
}

fn fixture_with<R, D>(
    engine: &mut dyn symtn::Engine,
    codomain: &GradedSpace<R>,
    domain: &GradedSpace<R>,
    diagonal: &[f64; 4],
) -> TensorMap<R, D>
where
    R: DeviceRule,
    D: FactorPayload,
{
    TensorMap::<R, D>::from_subblock_fn(engine, [codomain], [domain], |_, index| {
        let (re, im) = fixture_parts(diagonal, index[0], index[1]);
        D::entry(re, im)
    })
    .unwrap()
}

fn fixture<R, D>(
    engine: &mut dyn symtn::Engine,
    codomain: &GradedSpace<R>,
    domain: &GradedSpace<R>,
) -> TensorMap<R, D>
where
    R: DeviceRule,
    D: FactorPayload,
{
    fixture_with(engine, codomain, domain, &POSITIVE)
}

/// `sigma_max / sigma_min` of the same fixture at double precision.
///
/// Measured through `Complex64` for every payload: a real fixture embedded in
/// the complex field has the same singular values, and the imaginary part is
/// included exactly when the payload under test carries one.
fn measured_kappa<R, D>(
    engine: &mut dyn symtn::Engine,
    codomain: &GradedSpace<R>,
    domain: &GradedSpace<R>,
    diagonal: &[f64; 4],
) -> f64
where
    R: DeviceRule,
    D: FactorPayload,
{
    let wide =
        TensorMap::<R, Complex64>::from_subblock_fn(engine, [codomain], [domain], |_, index| {
            let (re, im) = fixture_parts(diagonal, index[0], index[1]);
            Complex64::new(
                re,
                if <D as CudaScalar>::IS_COMPLEX {
                    im
                } else {
                    0.0
                },
            )
        })
        .unwrap();
    let mut largest = 0.0_f64;
    let mut smallest = f64::INFINITY;
    for entry in &wide
        .svd_vals(engine, &codomain_axes(&wide), &domain_axes(&wide))
        .unwrap()
    {
        for &value in &entry.values {
            largest = largest.max(value);
            smallest = smallest.min(value);
        }
    }
    assert!(
        smallest > 0.0 && largest.is_finite(),
        "the fixture must have full rank in every coupled block"
    );
    largest / smallest
}

// ---------------------------------------------------------------------------
// Compact SVD
// ---------------------------------------------------------------------------

fn assert_device_svd_matches_host<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    codomain: &GradedSpace<R>,
    domain: &GradedSpace<R>,
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let source = fixture::<R, D>(engine, codomain, domain);
    let kappa = measured_kappa::<R, D>(engine, codomain, domain, &POSITIVE);
    let terms = source
        .materialize(engine)
        .unwrap()
        .dense_data()
        .unwrap()
        .len()
        .max(1);
    let norm = source.norm(engine).map(Into::<f64>::into).unwrap();
    assert!(norm > 0.0, "the SVD fixture [{}] is vacuous", D::NAME);
    let bound = tolerance::<D>(terms, norm, kappa);

    let source_payload = source
        .materialize(engine)
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    let Svd {
        u: host_u,
        s: host_s,
        vh: host_vh,
    } = source
        .svd_compact(engine, &codomain_axes(&source), &domain_axes(&source))
        .unwrap();

    let device = source.place(cuda).unwrap();
    let Svd {
        u: device_u,
        s: device_s,
        vh: device_vh,
    } = device
        .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let provider = source.rule() as *const R;
    for factor in [&device_u, &device_vh] {
        assert!(std::ptr::eq(factor.rule(), provider));
        assert_eq!(factor.placement(), symtn::Placement::Cuda(0));
    }
    assert!(std::ptr::eq(device_s.rule(), provider));
    assert_eq!(device_s.placement(), symtn::Placement::Cuda(0));

    let u = device_u.place(&mut symtn::CpuEngine::serial()).unwrap();
    let s = device_s.place(&mut symtn::CpuEngine::serial()).unwrap();
    let vh = device_vh.place(&mut symtn::CpuEngine::serial()).unwrap();
    for (actual, expected, what) in [(&u, &host_u, "svd u"), (&vh, &host_vh, "svd vh")] {
        assert_eq!(
            structure(actual),
            structure(expected),
            "{what} [{}]: structure",
            D::NAME
        );
    }

    assert_eq!(structure(&s), structure(&host_s), "svd s [{}]", D::NAME);

    // The spectrum is gauge independent, so it is a pointwise oracle.
    numerics::assert_slices_close_scaled(
        &format!("{} [{}]", "svd spectrum", D::NAME),
        s.materialize(engine).unwrap().dense_data().unwrap(),
        host_s.materialize(engine).unwrap().dense_data().unwrap(),
        terms,
        kappa,
    );

    // Descending and non-negative within every coupled sector: the contract
    // the truncation composition below relies on.
    for entry in &s.diagview(engine).unwrap() {
        let mut previous = f64::INFINITY;
        for (index, &value) in entry.values.iter().enumerate() {
            let re: f64 = value.into();
            assert!(
                re >= -bound,
                "svd spectrum [{}]: sector {:?} value {index} is negative ({re:e})",
                D::NAME,
                entry.sector
            );
            assert!(
                re <= previous + bound,
                "svd spectrum [{}]: sector {:?} is not descending at {index}",
                D::NAME,
                entry.sector
            );
            previous = re;
        }
    }

    // Isometry and reconstruction: the two identities that hold in any gauge.
    let identity_bound = tolerance::<D>(terms, 1.0, kappa);
    let host_product = u.adjoint(engine).unwrap().compose(engine, &u).unwrap();
    let host_result =
        TensorMap::<R, D>::isomorphism(engine, u.domain().iter(), u.domain().iter()).unwrap();
    assert_residual(
        engine,
        &host_product,
        &host_result,
        identity_bound,
        "svd u isometry",
    );
    let vh_adjoint = vh.adjoint(engine).unwrap();
    let host_result = vh.compose(engine, &vh_adjoint).unwrap();
    let host_result_2 =
        TensorMap::<R, D>::isomorphism(engine, vh.codomain().iter(), vh.codomain().iter()).unwrap();
    assert_residual(
        engine,
        &host_result,
        &host_result_2,
        identity_bound,
        "svd vh coisometry",
    );
    let s_payload = s.convert(engine).unwrap();
    let reconstruction = u
        .compose(engine, &s_payload)
        .unwrap()
        .compose(engine, &vh)
        .unwrap();
    assert_residual(
        engine,
        &reconstruction,
        &source,
        bound,
        "svd reconstruction",
    );

    // The source is an input, not scratch: bit for bit unchanged.
    assert_eq!(
        device
            .place(&mut symtn::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        source_payload
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_svd_compact_matches_the_host_at_every_payload() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let square = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let tall = u1_leg(&[(-1, 3), (0, 4), (1, 3)]);
    let su2 = su2_leg_2_2();
    let fermion = fermion_su2_leg_with([2, 2, 1]);

    for (codomain, domain) in [(&square, &square), (&tall, &square)] {
        assert_device_svd_matches_host::<_, f64>(engine, cuda, codomain, domain);
        assert_device_svd_matches_host::<_, Complex64>(engine, cuda, codomain, domain);
        assert_device_svd_matches_host::<_, f32>(engine, cuda, codomain, domain);
        assert_device_svd_matches_host::<_, Complex32>(engine, cuda, codomain, domain);
    }
    // Wide as well as tall, so both compact factor shapes are assembled.
    assert_device_svd_matches_host::<_, f32>(engine, cuda, &square, &tall);
    assert_device_svd_matches_host::<_, Complex32>(engine, cuda, &square, &tall);

    // SU(2): several quantum dimensions. fZ2 x U(1) x SU(2): fermionic signs
    // and non-Abelian recoupling in one provider.
    assert_device_svd_matches_host::<_, f32>(engine, cuda, &su2, &su2);
    assert_device_svd_matches_host::<_, Complex32>(engine, cuda, &su2, &su2);
    assert_device_svd_matches_host::<_, f32>(engine, cuda, &fermion, &fermion);
    assert_device_svd_matches_host::<_, Complex32>(engine, cuda, &fermion, &fermion);
}

// ---------------------------------------------------------------------------
// Compact QR (every payload)
// ---------------------------------------------------------------------------

fn assert_device_qr_matches_host<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    codomain: &GradedSpace<R>,
    domain: &GradedSpace<R>,
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let source = fixture::<R, D>(engine, codomain, domain);
    let kappa = measured_kappa::<R, D>(engine, codomain, domain, &POSITIVE);
    let terms = source.dense_data().unwrap().len().max(1);
    let norm = source.norm(engine).map(Into::<f64>::into).unwrap();
    let bound = tolerance::<D>(terms, norm, kappa);

    let Qr {
        q: host_q,
        r: host_r,
    } = source
        .qr_compact(engine, &codomain_axes(&source), &domain_axes(&source))
        .unwrap();
    let device = source.place(cuda).unwrap();
    let Qr {
        q: device_q,
        r: device_r,
    } = device
        .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let q = device_q.place(&mut symtn::CpuEngine::serial()).unwrap();
    let r = device_r.place(&mut symtn::CpuEngine::serial()).unwrap();

    assert_eq!(structure(&q), structure(&host_q), "qr q [{}]", D::NAME);
    assert_eq!(structure(&r), structure(&host_r), "qr r [{}]", D::NAME);

    // QR *is* gauge-fixed on device (positive diagonal), so — unlike the SVD —
    // host and device factors are the same object and compare pointwise.
    numerics::assert_slices_close_scaled(
        &format!("{} [{}]", "qr q", D::NAME),
        q.dense_data().unwrap(),
        host_q.dense_data().unwrap(),
        terms,
        kappa,
    );
    numerics::assert_slices_close_scaled(
        &format!("{} [{}]", "qr r", D::NAME),
        r.dense_data().unwrap(),
        host_r.dense_data().unwrap(),
        terms,
        kappa,
    );
    let host_product = q.adjoint(engine).unwrap().compose(engine, &q).unwrap();
    let host_result =
        TensorMap::<R, D>::isomorphism(engine, q.domain().iter(), q.domain().iter()).unwrap();

    assert_residual(
        engine,
        &host_product,
        &host_result,
        tolerance::<D>(terms, 1.0, kappa),
        "qr q isometry",
    );
    let reconstruction = q.compose(engine, &r).unwrap();
    assert_residual(engine, &reconstruction, &source, bound, "qr reconstruction");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_qr_compact_matches_the_host_at_every_payload() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    fn all_payloads<R: DeviceRule>(
        engine: &mut dyn symtn::Engine,
        cuda: &mut symtn::CudaEngine,
        codomain: &GradedSpace<R>,
        domain: &GradedSpace<R>,
    ) {
        assert_device_qr_matches_host::<_, f64>(engine, cuda, codomain, domain);
        assert_device_qr_matches_host::<_, Complex64>(engine, cuda, codomain, domain);
        assert_device_qr_matches_host::<_, f32>(engine, cuda, codomain, domain);
        assert_device_qr_matches_host::<_, Complex32>(engine, cuda, codomain, domain);
    }

    let square = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let tall = u1_leg(&[(-1, 3), (0, 4), (1, 3)]);
    let su2 = su2_leg_2_2();
    let fermion = fermion_su2_leg_with([2, 2, 1]);

    // Square, tall and wide blocks.
    for (codomain, domain) in [(&square, &square), (&tall, &square), (&square, &tall)] {
        all_payloads(engine, cuda, codomain, domain);
    }
    // Dual legs: the coupled sectors are the duals of the nondual case.
    let dual_square = square.dual().unwrap();
    let dual_tall = tall.dual().unwrap();
    all_payloads(engine, cuda, &dual_tall, &dual_square);
    // SU(2): several quantum dimensions. fZ2 x U(1) x SU(2): fermionic signs
    // and non-Abelian recoupling in one provider.
    all_payloads(engine, cuda, &su2, &su2);
    all_payloads(engine, cuda, &fermion, &fermion);
}

/// The factorization laws where the QR is *not* unique, so no pointwise host
/// comparison applies: `Q R = A`, `Q^H Q = 1`, block structure equal to the
/// host's, and every `R_jj` real and non-negative.
fn assert_device_qr_laws<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    source: &TensorMap<R, D>,
    what: &str,
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let terms = source.dense_data().unwrap().len().max(1);
    let norm = source.norm(engine).map(Into::<f64>::into).unwrap();
    let bound = tolerance::<D>(terms, norm, 1.0);
    let Qr {
        q: host_q,
        r: host_r,
    } = source
        .qr_compact(engine, &codomain_axes(source), &domain_axes(source))
        .unwrap();
    let Qr { q, r } = source
        .place(cuda)
        .unwrap()
        .qr_compact(cuda, &codomain_axes(source), &domain_axes(source))
        .unwrap();
    let q = q.place(&mut symtn::CpuEngine::serial()).unwrap();
    let r = r.place(&mut symtn::CpuEngine::serial()).unwrap();
    assert_eq!(structure(&q), structure(&host_q), "{what} q [{}]", D::NAME);
    assert_eq!(structure(&r), structure(&host_r), "{what} r [{}]", D::NAME);
    let reconstruction = q.compose(engine, &r).unwrap();
    assert_residual(engine, &reconstruction, source, bound, what);
    let host_product = q.adjoint(engine).unwrap().compose(engine, &q).unwrap();
    let host_result =
        TensorMap::<R, D>::isomorphism(engine, q.domain().iter(), q.domain().iter()).unwrap();
    assert_residual(
        engine,
        &host_product,
        &host_result,
        tolerance::<D>(terms, 1.0, 1.0),
        what,
    );
    for block in 0..r.subblock_count() {
        let view = r.subblock(block).unwrap();
        let (rows, cols) = (view.shape()[0], view.shape()[1]);
        let (row_stride, col_stride) = (view.strides()[0], view.strides()[1]);
        for j in 0..rows.min(cols) {
            let (re, im) =
                r.dense_data().unwrap()[view.offset() + j * (row_stride + col_stride)].parts();
            assert!(
                re >= -bound && im.abs() <= bound,
                "{what} R diagonal [{}]: block {block} entry {j} is {re}+{im}i",
                D::NAME
            );
        }
    }
}

/// Rank-deficient blocks (rank one per coupled sector) and a rank-2 codomain
/// with a dual leg, at every payload.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_qr_compact_obeys_its_laws_on_rank_deficient_and_dual_multileg_blocks() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    fn cases<D: FactorPayload>(cuda: &mut symtn::CudaEngine, engine: &mut dyn symtn::Engine) {
        let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
        // `a_ij = u_i v_j`, the product formed in `D` itself, so every coupled
        // block has rank one at every payload: a real `D` drops the imaginary
        // part of `u` and `v` before the product, not of the product.
        let rank_one =
            TensorMap::<U1FusionRule, D>::from_subblock_fn(engine, [&leg], [&leg], |_, index| {
                let (i, j) = (index[0] as f64, index[1] as f64);
                let u = D::entry(1.0 + 0.5 * i, 0.25 * i);
                let v = D::entry(1.0 + 0.25 * j, -0.125 * j);
                u * v
            })
            .unwrap();
        assert_device_qr_laws(engine, cuda, &rank_one, "rank-one qr");

        let small = u1_leg(&[(-1, 1), (0, 2), (1, 1)]);
        let dual = small.dual().unwrap();
        let multileg = TensorMap::<U1FusionRule, D>::from_subblock_fn(
            engine,
            [&small, &dual],
            [&small],
            |_, index| {
                let key = 3 * index[0] + 5 * index[1] + 7 * index[2];
                D::entry(
                    (key % 8) as f64 / 8.0 + if index[0] == index[2] { 2.0 } else { 0.0 },
                    ((index[0] + 2 * index[1] + index[2]) % 4) as f64 / 8.0,
                )
            },
        )
        .unwrap();
        assert_device_qr_laws(engine, cuda, &multileg, "dual multileg qr");
    }

    cases::<f64>(cuda, engine);
    cases::<Complex64>(cuda, engine);
    cases::<f32>(cuda, engine);
    cases::<Complex32>(cuda, engine);
}

/// The positive-diagonal gauge the backend applies on device, read through the
/// public per-sector diagonal of the `bond <- bond` triangular factor.
///
/// The positivity is exact: it is the sign the gauge step applies, not a
/// computed quantity. Reality of the diagonal is bounded, not exact, because
/// the sign is applied as a multiplication.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_qr_returns_the_positive_diagonal_gauge_at_every_payload() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    fn assert_gauge<D: FactorPayload>(
        engine: &mut dyn symtn::Engine,
        cuda: &mut symtn::CudaEngine,
        leg: &GradedSpace<U1FusionRule>,
    ) {
        let source = fixture::<U1FusionRule, D>(engine, leg, leg);
        let terms = source.dense_data().unwrap().len().max(1);
        let Qr { r, .. } = source
            .place(cuda)
            .unwrap()
            .qr_compact(cuda, &codomain_axes(&source), &domain_axes(&source))
            .unwrap();
        let spectra = r
            .place(&mut symtn::CpuEngine::serial())
            .unwrap()
            .diagview(engine)
            .unwrap();
        assert!(
            !spectra.is_empty(),
            "the triangular factor [{}] has no coupled blocks",
            D::NAME
        );
        for entry in &spectra {
            for value in &entry.values {
                let (re, im) = value.parts();
                let bound = tolerance::<D>(terms, re.abs(), 1.0);
                assert!(
                    re > 0.0 && im.abs() <= bound,
                    "qr R diagonal [{}]: sector {:?} entry {re}+{im}i is not positive real \
                     within {bound:e}",
                    D::NAME,
                    entry.sector
                );
            }
        }
    }

    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    assert_gauge::<f64>(engine, cuda, &leg);
    assert_gauge::<Complex64>(engine, cuda, &leg);
    assert_gauge::<f32>(engine, cuda, &leg);
    assert_gauge::<Complex32>(engine, cuda, &leg);
}

/// A hand-computed complex phase: `A = [[-2i, 1+i], [0, 3i]]` is already upper
/// triangular, so its positive-diagonal QR is `Q = diag(-i, i)` and
/// `R = Q^H A = [[2, -1+i], [0, 3]]` — the phase of `R_jj` is complex, not a
/// sign, so a gauge applied only as `+-1` fails here.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_qr_fixes_a_hand_computed_complex_phase() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    fn case<D: FactorPayload>(engine: &mut dyn symtn::Engine, cuda: &mut symtn::CudaEngine) {
        let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)]).unwrap();
        let a = [[(0.0, -2.0), (1.0, 1.0)], [(0.0, 0.0), (0.0, 3.0)]];
        let q_expected = [[(0.0, -1.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, 1.0)]];
        let r_expected = [[(2.0, 0.0), (-1.0, 1.0)], [(0.0, 0.0), (3.0, 0.0)]];
        let source =
            TensorMap::<U1FusionRule, D>::from_subblock_fn(engine, [&leg], [&leg], |_, x| {
                let (re, im) = a[x[0]][x[1]];
                D::entry(re, im)
            })
            .unwrap();
        let Qr { q, r } = source
            .place(cuda)
            .unwrap()
            .qr_compact(cuda, &codomain_axes(&source), &domain_axes(&source))
            .unwrap();
        let bound = tolerance::<D>(4, 3.0, 1.0);
        for (factor, expected, what) in [(q, q_expected, "q"), (r, r_expected, "r")] {
            let factor = factor.place(&mut symtn::CpuEngine::serial()).unwrap();
            let view = factor.subblock(0).unwrap();
            for (row, expected_row) in expected.iter().enumerate() {
                for (col, &(re, im)) in expected_row.iter().enumerate() {
                    let index = view.offset() + row * view.strides()[0] + col * view.strides()[1];
                    let actual = factor.dense_data().unwrap()[index];
                    assert!(
                        actual.distance(D::entry(re, im)) <= bound,
                        "hand qr {what} [{}] ({row}, {col}): {actual:?}, expected {re}+{im}i",
                        D::NAME
                    );
                }
            }
        }
    }

    case::<Complex64>(engine, cuda);
    case::<Complex32>(engine, cuda);
}

// ---------------------------------------------------------------------------
// Hermitian eigendecomposition
// ---------------------------------------------------------------------------

fn assert_device_eigh_matches_host<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    leg: &GradedSpace<R>,
    diagonal: &[f64; 4],
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let source = fixture_with::<R, D>(engine, leg, leg, diagonal);
    let kappa = measured_kappa::<R, D>(engine, leg, leg, diagonal);
    let terms = source
        .materialize(engine)
        .unwrap()
        .dense_data()
        .unwrap()
        .len()
        .max(1);
    let norm = source.norm(engine).map(Into::<f64>::into).unwrap();
    let bound = tolerance::<D>(terms, norm, kappa);

    let Eigh {
        d: host_d,
        v: _host_v,
    } = source
        .eigh_full(
            engine,
            &codomain_axes(&source),
            &domain_axes(&source),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let device = source.place(cuda).unwrap();
    let Eigh {
        d: device_d,
        v: device_v,
    } = device
        .eigh_full(
            cuda,
            &codomain_axes(&device),
            &domain_axes(&device),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let d = device_d.place(&mut symtn::CpuEngine::serial()).unwrap();
    let v = device_v.place(&mut symtn::CpuEngine::serial()).unwrap();

    assert_eq!(structure(&d), structure(&host_d), "eigh d [{}]", D::NAME);

    // Eigenvalues are gauge independent up to the documented ascending
    // ordering, which both sides share, so they compare pointwise.
    numerics::assert_slices_close_scaled(
        &format!("{} [{}]", "eigh spectrum", D::NAME),
        d.materialize(engine).unwrap().dense_data().unwrap(),
        host_d.materialize(engine).unwrap().dense_data().unwrap(),
        terms,
        kappa,
    );

    // Ascending within every coupled sector.
    for entry in &d.diagview(engine).unwrap() {
        let mut previous = f64::NEG_INFINITY;
        for (index, &value) in entry.values.iter().enumerate() {
            let value: f64 = value.into();
            assert!(
                value >= previous - bound,
                "eigh spectrum [{}]: sector {:?} is not ascending at {index}",
                D::NAME,
                entry.sector
            );
            previous = value;
        }
    }
    let host_result = v.adjoint(engine).unwrap().compose(engine, &v).unwrap();
    let host_result_2 =
        TensorMap::<R, D>::isomorphism(engine, v.domain().iter(), v.domain().iter()).unwrap();

    assert_residual(
        engine,
        &host_result,
        &host_result_2,
        tolerance::<D>(terms, 1.0, kappa),
        "eigh v isometry",
    );
    let v_adjoint = v.adjoint(engine).unwrap();
    let d_payload = d.convert(engine).unwrap();
    let host_result = v
        .compose(engine, &d_payload)
        .unwrap()
        .compose(engine, &v_adjoint)
        .unwrap();
    assert_residual(engine, &host_result, &source, bound, "eigh reconstruction");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_eigh_full_matches_the_host_at_every_payload() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let u1 = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let su2 = su2_leg_2_2();
    let fermion = fermion_su2_leg_with([2, 2, 1]);

    // Both the positive-definite and the indefinite fixture: the second is
    // what separates the ascending-`lambda` contract from the former
    // `|lambda|`-descending order.
    for diagonal in [&POSITIVE, &INDEFINITE] {
        assert_device_eigh_matches_host::<_, f64>(engine, cuda, &u1, diagonal);
        assert_device_eigh_matches_host::<_, Complex64>(engine, cuda, &u1, diagonal);
        assert_device_eigh_matches_host::<_, f32>(engine, cuda, &u1, diagonal);
        assert_device_eigh_matches_host::<_, Complex32>(engine, cuda, &u1, diagonal);
        assert_device_eigh_matches_host::<_, f32>(engine, cuda, &su2, diagonal);
        assert_device_eigh_matches_host::<_, Complex32>(engine, cuda, &su2, diagonal);
        assert_device_eigh_matches_host::<_, f32>(engine, cuda, &fermion, diagonal);
        assert_device_eigh_matches_host::<_, Complex32>(engine, cuda, &fermion, diagonal);
    }
}

/// The device Hermitian admission rule at the payload's own epsilon.
///
/// The perturbed fixture's relative anti-Hermitian residual sits between the
/// default thresholds `eps(f64)^(3/4)` and `eps(f32)^(3/4)`: an `f32` block is
/// entitled to it and is admitted, and the `f64` twin of the *same numbers*
/// is not — which is the whole point of resolving the tolerance in the real
/// lane.
///
/// The perturbation is a power of two added to a power of two, so it is exact
/// in `f32` and the `f64` twin holds its widening.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_eigh_admits_a_nearly_hermitian_single_precision_block() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    fn perturbed<D: FactorPayload>(
        engine: &mut dyn symtn::Engine,
        cuda: &mut symtn::CudaEngine,
        leg: &GradedSpace<U1FusionRule>,
        skew: f64,
    ) -> TensorMap<U1FusionRule, D, CudaStorage<D>> {
        TensorMap::<U1FusionRule, D>::from_subblock_fn(engine, [leg], [leg], |_, index| {
            let (re, im) = fixture_parts(&POSITIVE, index[0], index[1]);
            if index[0] > index[1] {
                D::entry(re + skew, im)
            } else {
                D::entry(re, im)
            }
        })
        .unwrap()
        .place(cuda)
        .unwrap()
    }

    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    // 2^-20 against a fixture of Frobenius norm >= 8: a relative residual near
    // 6e-8, inside eps(f32)^(3/4) = 6.4e-6 and far outside
    // eps(f64)^(3/4) = 1.8e-12.
    let skew = (-20.0_f64).exp2();

    assert!(
        perturbed::<f32>(engine, cuda, &leg, skew)
            .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
            .is_ok(),
        "an f32 block within eps(f32)^(3/4) must be admitted"
    );
    assert!(
        perturbed::<Complex32>(engine, cuda, &leg, skew)
            .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
            .is_ok(),
        "a Complex32 block within eps(f32)^(3/4) must be admitted"
    );
    assert!(
        perturbed::<f64>(engine, cuda, &leg, skew)
            .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
            .err()
            .unwrap()
            .report()
            .contains("eigh requires Hermitian coupled-sector blocks"),
        "the same numbers at f64 exceed eps(f64)^(3/4) and must be rejected"
    );

    // A genuinely non-Hermitian block is rejected at every payload, and the
    // rejection names the requirement rather than the storage.
    let gross = 0.5;
    for (name, error) in [
        (
            "f64",
            perturbed::<f64>(engine, cuda, &leg, gross)
                .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
                .err(),
        ),
        (
            "c64",
            perturbed::<Complex64>(engine, cuda, &leg, gross)
                .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
                .err(),
        ),
        (
            "f32",
            perturbed::<f32>(engine, cuda, &leg, gross)
                .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
                .err(),
        ),
        (
            "c32",
            perturbed::<Complex32>(engine, cuda, &leg, gross)
                .eigh_full(cuda, &[0], &[1], HermitianTol::DEFAULT)
                .err(),
        ),
    ] {
        assert!(
            matches!(
                &error,
                Some(symtn::Error::Operation(error))
                    if matches!(**error, symtn::error::OperationError::InvalidArgument { .. })
            ),
            "{name}: a non-Hermitian block must be rejected as a precondition, got {error:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Inverse and left solve
// ---------------------------------------------------------------------------

/// Four divisor blocks of orders 2, 3, 2 and 64, with right-hand sides of
/// widths 1, 2, 3 and 1: the two blocks of order 2 share a factorization and not
/// a solve. Their rows are rotated differently, so their pivots differ too. The
/// block of order 64 joins the batch in the stack and takes cuSOLVER's calls in
/// a tensor of its own.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_inv_and_solve_match_the_host_at_every_payload() {
    /// The singular values of every block lie in `[0.7, 8.6]`: Gershgorin's
    /// discs around the diagonal have a radius of at most `2 * |0.25 + 0.125i|`.
    const KAPPA: f64 = 8.6 / 0.7;

    fn case<D: FactorPayload + AdvancedLinalgScalar>(cuda: &mut symtn::CudaEngine) {
        let engine = &mut symtn::CpuEngine::serial();
        let (rows, cols) = (&[0], &[1]);
        let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2), (2, 64)]);
        let widths = u1_leg(&[(-1, 1), (0, 2), (1, 3), (2, 1)]);
        let [middle, last, large] = [0, 1, 2].map(|q| U1Irrep::new(q).unwrap());
        let divisors = [0, 1, 2].map(|member| {
            TensorMap::<_, D>::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
                let last = *trees.coupled() == last;
                let (order, off_diagonal) = match *trees.coupled() {
                    q if q == middle => (3, 1.0),
                    q if q == large => (64, 1.0 / 64.0),
                    _ => (2, 1.0),
                };
                let diagonal = if last { &INDEFINITE } else { &POSITIVE };
                let row = (at[0] + member + usize::from(last)) % order;
                let (re, im) = fixture_parts(diagonal, row, at[1]);
                let scale = if row == at[1] { 1.0 } else { off_diagonal };
                D::entry(scale * re, scale * im)
            })
            .unwrap()
        });
        let rhs = [0, 1, 2].map(|member| {
            TensorMap::<_, D>::from_subblock_fn(engine, [&leg], [&widths], |trees, at| {
                let last = usize::from(*trees.coupled() == last);
                let re = 1 + at[0] + 3 * at[1] + member + 5 * last;
                D::entry(re as f64, at[0] as f64 - 2.0 * at[1] as f64)
            })
            .unwrap()
        });
        let check = |engine: &mut symtn::CpuEngine, what: &str, actual: &_, expected: &_| {
            let expected: &TensorMap<U1FusionRule, D> = expected;
            let scale = expected.norm(engine).map(Into::<f64>::into).unwrap();
            let terms = expected.dense_data().unwrap().len();
            let bound = tolerance::<D>(terms, scale, KAPPA);
            assert_residual(engine, actual, expected, bound, what);
        };

        let [a, b] = [&divisors, &rhs].map(|members| {
            let stack = StackedTensorMap::pack(members).unwrap();
            stack.place(cuda).unwrap()
        });
        let inverses = a.inv(cuda, rows, cols).unwrap().place(engine).unwrap();
        let before = cuda_transfer_stats().solver_calls;
        let solutions = a.solve(cuda, rows, cols, &b, rows, cols).unwrap();
        // Three orders to factor and four shapes to solve.
        assert_eq!(cuda_transfer_stats().solver_calls - before, 7);
        let solutions = solutions.place(engine).unwrap();
        for (i, (a, b)) in divisors.iter().zip(&rhs).enumerate() {
            let expected = [
                a.inv(engine, rows, cols).unwrap(),
                a.solve(engine, rows, cols, b, rows, cols).unwrap(),
            ];
            let [a, b] = [a, b].map(|t| t.place(cuda).unwrap());
            let before = cuda_transfer_stats().solver_calls;
            let own = [
                a.inv(cuda, rows, cols).unwrap(),
                a.solve(cuda, rows, cols, &b, rows, cols).unwrap(),
            ];
            // Orders 2 and 3 in batches: 4 and 5 calls. Order 64: 2 each.
            assert_eq!(cuda_transfer_stats().solver_calls - before, 13);
            let own = own.map(|t| t.place(engine).unwrap());
            let members = [&inverses, &solutions].map(|stack| stack.member(engine, i).unwrap());
            for (name, at) in [("inv", 0), ("solve", 1)] {
                check(engine, &format!("{name} {i}"), &own[at], &expected[at]);
                let what = format!("{name} member {i}");
                check(engine, &what, &members[at], &expected[at]);
            }
        }
    }

    let cuda = &mut crate::common::cuda_engine();
    case::<f64>(cuda);
    case::<Complex64>(cuda);
    case::<f32>(cuda);
    case::<Complex32>(cuda);
}

/// A Hermitian member takes the eigendecomposition, one whose rows are rotated
/// scaling and squaring. The last is rotated and then scaled by a similarity of
/// powers of 16, which the balancing removes and has to be undone.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_exp_matches_the_host_at_every_payload() {
    /// The relative condition number of the exponential is about the norm of
    /// the balanced block, at most `8 + 2 * |0.25 + 0.125i|` (Gershgorin).
    const KAPPA: f64 = 8.6;

    fn case<D: FactorPayload + AdvancedLinalgScalar>(cuda: &mut symtn::CudaEngine) {
        let engine = &mut symtn::CpuEngine::serial();
        let (rows, cols) = (&[0], &[1]);
        let leg = u1_leg(&[(0, 2), (1, 3)]);
        let members = [(0, 1.0), (1, 1.0), (0, 1.0), (1, 16.0_f64)].map(|(rotation, base)| {
            TensorMap::<_, D>::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
                let order = 2 + usize::from(*trees.coupled() == U1Irrep::new(1).unwrap());
                let (re, im) = fixture_parts(&POSITIVE, (at[0] + rotation) % order, at[1]);
                let scale = base.powi(at[1] as i32 - at[0] as i32);
                D::entry(re * scale, im * scale)
            })
            .unwrap()
        });
        let stack = StackedTensorMap::pack(&members).unwrap();
        let stack = stack.place(cuda).unwrap().exp(cuda, rows, cols).unwrap();
        let stack = stack.place(engine).unwrap();
        for (i, t) in members.iter().enumerate() {
            let expected = t.exp(engine, rows, cols).unwrap();
            let scale = expected.norm(engine).map(Into::<f64>::into).unwrap();
            let bound = tolerance::<D>(expected.dense_data().unwrap().len(), scale, KAPPA);
            let own = t.place(cuda).unwrap().exp(cuda, rows, cols).unwrap();
            let own = own.place(engine).unwrap();
            assert_residual(engine, &own, &expected, bound, &format!("exp {i}"));
            let member = stack.member(engine, i).unwrap();
            assert_residual(
                engine,
                &member,
                &expected,
                bound,
                &format!("exp member {i}"),
            );
        }
    }

    let cuda = &mut crate::common::cuda_engine();
    case::<f64>(cuda);
    case::<Complex64>(cuda);
    case::<f32>(cuda);
    case::<Complex32>(cuda);
}

// ---------------------------------------------------------------------------
// Rejection order
// ---------------------------------------------------------------------------

/// The capability and operand boundaries precede every device action, at every
/// payload.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_factorization_rejections_do_not_depend_on_the_payload() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    fn assert_rejections<D: FactorPayload>(
        cuda: &mut symtn::CudaEngine,
        engine: &mut dyn symtn::Engine,
        leg: &GradedSpace<U1FusionRule>,
    ) {
        let device = fixture::<U1FusionRule, D>(engine, leg, leg)
            .place(cuda)
            .unwrap();
        let lazy = device.adjoint(cuda).unwrap();

        let before = cuda_transfer_stats();
        for (operation, error) in [
            (
                "svd_compact",
                lazy.svd_compact(cuda, &codomain_axes(&lazy), &domain_axes(&lazy))
                    .err(),
            ),
            (
                "eigh_full",
                lazy.eigh_full(
                    cuda,
                    &codomain_axes(&lazy),
                    &domain_axes(&lazy),
                    HermitianTol::DEFAULT,
                )
                .err(),
            ),
        ] {
            assert!(
                matches!(&error, Some(Error::UnsupportedOnDevice(message))
                    if message.contains(operation) && message.contains("lazy adjoint")),
                "{operation} [{}]: {error:?}",
                D::NAME
            );
        }
        // No lease, no plan, no allocation, no transfer.
        assert_eq!(
            cuda_transfer_stats(),
            before,
            "a rejected device factorization [{}] touched the device",
            D::NAME
        );
    }

    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    assert_rejections::<f64>(cuda, engine, &leg);
    assert_rejections::<Complex64>(cuda, engine, &leg);
    assert_rejections::<f32>(cuda, engine, &leg);
    assert_rejections::<Complex32>(cuda, engine, &leg);
}

// ---------------------------------------------------------------------------
// Factor blocks at unaligned offsets
// ---------------------------------------------------------------------------

/// Region copies at 4- and 8-byte elements.
///
/// The aligned whole-factor route copies each block straight into its sector
/// region, so the copy must report each offset destination view's true
/// alignment to cuTENSOR. Which offsets are unaligned depends on the element
/// size, so `f32` (4 bytes) and `Complex32` (8 bytes) change the set: every degeneracy pair below puts the second sector's
/// block at an **odd** element offset (9, 25, 9), which is unaligned for all
/// four payload sizes at once. `(4, 2)` and `(2, 2)` are the controls.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_factorizations_handle_blocks_at_unaligned_offsets_at_every_payload() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let u1 = Arc::new(U1FusionRule);

    for (d0, d1) in [(3usize, 2usize), (5, 2), (3, 3), (4, 2), (2, 2)] {
        let leg = GradedSpace::new(Arc::clone(&u1), [(charge(0), d0), (charge(1), d1)]).unwrap();
        assert_device_svd_matches_host::<_, f32>(engine, cuda, &leg, &leg);
        assert_device_svd_matches_host::<_, Complex32>(engine, cuda, &leg, &leg);
        assert_device_svd_matches_host::<_, f64>(engine, cuda, &leg, &leg);
        assert_device_svd_matches_host::<_, Complex64>(engine, cuda, &leg, &leg);
        assert_device_qr_matches_host::<_, f32>(engine, cuda, &leg, &leg);
        assert_device_qr_matches_host::<_, Complex32>(engine, cuda, &leg, &leg);
        assert_device_qr_matches_host::<_, f64>(engine, cuda, &leg, &leg);
        assert_device_qr_matches_host::<_, Complex64>(engine, cuda, &leg, &leg);
    }
}

// ---------------------------------------------------------------------------
// The truncation composition at single precision
// ---------------------------------------------------------------------------

/// Device `svd_compact` -> `place` -> `diagview` -> `find_truncated` ->
/// `restrict_*` reproduces the host composition (host `svd_compact` and the
/// same primitives) **at the same dtype**.
///
/// The kept bond space is asserted exactly: the fixture's singular values are
/// well separated, so the rank budget is not at a tie and the documented
/// near-tie behaviour does not apply. The discarded-weight
/// postcondition is compared within the spectrum's own tolerance.
fn assert_truncation_composition<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    leg: &GradedSpace<R>,
    truncation: &Truncation,
) where
    R: DeviceRule + std::fmt::Debug,
    D: FactorPayload + symtn::bounds::SpectrumMagnitude,
{
    let source = fixture::<R, D>(engine, leg, leg);
    let kappa = measured_kappa::<R, D>(engine, leg, leg, &POSITIVE);
    let terms = source.dense_data().unwrap().len().max(1);
    let bound = tolerance::<D>(
        terms,
        source.norm(engine).map(Into::<f64>::into).unwrap(),
        kappa,
    );

    let expected = {
        let Svd { u, s, vh } = source
            .svd_compact(engine, &codomain_axes(&source), &domain_axes(&source))
            .unwrap();
        let found = s.domain()[0]
            .find_truncated(&s.diagview(engine).unwrap(), truncation)
            .unwrap();
        let s = s
            .restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])
            .unwrap();
        let mut singular_values = s.diagview(engine).unwrap();
        singular_values.sort_by(|left, right| left.sector.cmp(&right.sector));
        (
            u.restrict_leg(engine, &[(u.codomain_rank(), &found.selection)])
                .unwrap(),
            s,
            vh.restrict_leg(engine, &[(0, &found.selection)]).unwrap(),
            singular_values,
            found.error,
        )
    };
    let (expected_u, expected_s, expected_vh, expected_values, expected_error) = expected;

    let Svd {
        u: device_u,
        s: device_s,
        vh: device_vh,
    } = source
        .place(cuda)
        .unwrap()
        .svd_compact(cuda, &codomain_axes(&source), &domain_axes(&source))
        .unwrap();
    let u = device_u.place(&mut symtn::CpuEngine::serial()).unwrap();
    let s = device_s.place(&mut symtn::CpuEngine::serial()).unwrap();
    let vh = device_vh.place(&mut symtn::CpuEngine::serial()).unwrap();

    let found = s.domain()[0]
        .find_truncated(&s.diagview(engine).unwrap(), truncation)
        .unwrap();
    let selection = &found.selection;
    let u = u
        .restrict_leg(engine, &[(u.codomain_rank(), selection)])
        .unwrap();
    let s = s
        .restrict_leg(engine, &[(0, selection), (1, selection)])
        .unwrap();
    let vh = vh.restrict_leg(engine, &[(0, selection)]).unwrap();

    assert_eq!(
        *selection.subspace(),
        expected_s.domain()[0],
        "kept bond space [{}]",
        D::NAME
    );
    for (actual, expected, what) in [(&u, &expected_u, "u"), (&vh, &expected_vh, "vh")] {
        assert_eq!(
            structure(actual),
            structure(expected),
            "truncated {what} [{}]",
            D::NAME
        );
    }

    assert_eq!(
        structure(&s),
        structure(&expected_s),
        "truncated s [{}]",
        D::NAME
    );

    let mut kept = s.diagview(engine).unwrap();
    kept.sort_by(|left, right| left.sector.cmp(&right.sector));
    assert_eq!(kept.len(), expected_values.len());
    for (actual, oracle) in kept.iter().zip(&expected_values) {
        assert_eq!(actual.sector, oracle.sector);
        assert_eq!(actual.values.len(), oracle.values.len());
        for (&value, &reference) in actual.values.iter().zip(&oracle.values) {
            let re: f64 = value.into();
            let reference = symtn::bounds::SpectrumMagnitude::magnitude(reference);
            assert!(
                (re - reference).abs() <= bound,
                "kept spectrum [{}]: {re} against {reference}",
                D::NAME
            );
        }
    }
    assert!(
        (found.error - expected_error).abs() <= bound,
        "discarded weight [{}]: {} against {}",
        D::NAME,
        found.error,
        expected_error
    );
    let s_payload = s.convert(engine).unwrap();
    let host_product = u
        .compose(engine, &s_payload)
        .unwrap()
        .compose(engine, &vh)
        .unwrap();
    let expected_s_payload = expected_s.convert(engine).unwrap();
    let host_result = expected_u
        .compose(engine, &expected_s_payload)
        .unwrap()
        .compose(engine, &expected_vh)
        .unwrap();

    // Reconstruction of the truncated triple, which is the postcondition a
    // caller composing this recipe actually relies on.
    assert_residual(
        engine,
        &host_product,
        &host_result,
        bound,
        "truncated reconstruction",
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn the_device_truncation_composition_matches_the_host_composition_at_every_payload() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let su2 = su2_leg_2_2();

    // Every budget lands in a gap of the fixture's spectrum, so no `rank`
    // boundary falls on a tie and the kept space is exactly the host's.
    // Sector diagonals are `(8, 4)`, `(8, 4, 2)`, `(8, 4)` for U(1) and
    // `(8, 4)` twice for SU(2), whose quantum dimensions are `1` and `2`:
    // `3` keeps every `8` and `6` keeps every `8` and `4`. The near-tie
    // near-tie behaviour is therefore out of scope here by
    // construction, not by tolerance.
    for truncation in [Truncation::full(), Truncation::rank(3), Truncation::rank(6)] {
        assert_truncation_composition::<_, f64>(engine, cuda, &leg, &truncation);
        assert_truncation_composition::<_, Complex64>(engine, cuda, &leg, &truncation);
        assert_truncation_composition::<_, f32>(engine, cuda, &leg, &truncation);
        assert_truncation_composition::<_, Complex32>(engine, cuda, &leg, &truncation);
        assert_truncation_composition::<_, f32>(engine, cuda, &su2, &truncation);
        assert_truncation_composition::<_, Complex32>(engine, cuda, &su2, &truncation);
    }
}

// ---------------------------------------------------------------------------
// Cost contract
// ---------------------------------------------------------------------------

/// Same device work, half the bytes — for the factorizations.
///
/// Relative and same-process: the single-precision run of a fixture is
/// compared against the double-precision run of the *same* fixture in the same
/// test binary, so no absolute platform constant appears. Call counts must be
/// equal (the schedule does not depend on the payload dtype) and payload
/// bytes exactly halved (the element size does). The EIGH Hermiticity
/// admission's job table and per-tile results are index and `f64` metadata
/// whose size does not depend on the dtype; they are what remains of
/// `2·narrow − wide`.
#[test]
#[ignore = "requires a real CUDA device"]
fn device_factorizations_cost_the_same_calls_and_half_the_bytes() {
    let cuda = &mut crate::common::cuda_engine();
    // Payload traffic only: the small-block QR kernel's job table is index
    // metadata whose size does not depend on the dtype (its field
    // independence is checked below), so QR takes the per-block route here.
    symtn_dense::set_cuda_small_factor_costs(
        cuda,
        Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK),
    );
    let engine = &mut symtn::CpuEngine::serial();
    type Cost = (u64, u64, u64, u64, u64, u64, u64);

    fn measure<D: FactorPayload>(
        cuda: &mut symtn::CudaEngine,
        engine: &mut dyn symtn::Engine,
        leg: &GradedSpace<U1FusionRule>,
    ) -> Cost {
        let device = fixture::<U1FusionRule, D>(engine, leg, leg)
            .place(cuda)
            .unwrap();
        // Warm the lane, the scalar operands and the kernels of this dtype.
        drop(
            device
                .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );
        drop(
            device
                .eigh_full(
                    cuda,
                    &codomain_axes(&device),
                    &domain_axes(&device),
                    HermitianTol::DEFAULT,
                )
                .unwrap(),
        );
        drop(
            device
                .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );

        let before = cuda_transfer_stats();
        drop(
            device
                .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );
        drop(
            device
                .eigh_full(
                    cuda,
                    &codomain_axes(&device),
                    &domain_axes(&device),
                    HermitianTol::DEFAULT,
                )
                .unwrap(),
        );
        drop(
            device
                .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );
        let after = cuda_transfer_stats();
        // Every other upload is payload-typed (the gauges upload nothing).
        (
            after.h2d_calls - before.h2d_calls,
            after.h2d_bytes - before.h2d_bytes,
            after.d2h_calls - before.d2h_calls,
            after.d2h_bytes - before.d2h_bytes,
            after.device_allocs - before.device_allocs,
            after.copy_calls - before.copy_calls,
            after.gemm_calls - before.gemm_calls,
        )
    }

    let degeneracies = [(-1, 2), (0, 3), (1, 2)];
    let leg = u1_leg(&degeneracies);
    // One admission job and one tile per coupled sector (each block below
    // the tile size): a `5 + 3J`-word table and six `f64` per tile.
    let sectors = degeneracies.len() as u64;
    let (table_bytes, result_bytes) = (8 * (5 + 3 * sectors), 48 * sectors);

    for (narrow, wide, name) in [
        (
            measure::<f32>(cuda, engine, &leg),
            measure::<f64>(cuda, engine, &leg),
            "f32/f64",
        ),
        (
            measure::<Complex32>(cuda, engine, &leg),
            measure::<Complex64>(cuda, engine, &leg),
            "c32/c64",
        ),
    ] {
        eprintln!("factorization cost {name}: narrow {narrow:?} wide {wide:?}");
        assert_eq!(
            (narrow.0, narrow.2, narrow.4, narrow.5, narrow.6),
            (wide.0, wide.2, wide.4, wide.5, wide.6),
            "{name}: (h2d_calls, d2h_calls, device_allocs, copy_calls, gemm_calls) \
             must not depend on the payload dtype"
        );
        assert!(wide.1 > 0 && wide.3 > 0, "{name}: vacuous byte counts");
        assert_eq!(
            narrow.1 * 2 - wide.1,
            table_bytes,
            "{name}: payload h2d bytes must be halved"
        );
        assert_eq!(
            narrow.3 * 2 - wide.3,
            result_bytes,
            "{name}: payload d2h bytes must be halved"
        );
    }
}

/// Complex device QR does the real path's device work on each route: the
/// same calls, allocations, copies, GEMMs, solver calls and kernel launches,
/// one scalar download, and uploads of the same bytes (both factors are
/// zeroed on the device; the small-block kernel uploads only its job table,
/// which does not depend on the field). Relative and same-process, so no
/// platform constant appears.
#[test]
#[ignore = "requires a real CUDA device"]
fn complex_device_qr_costs_the_real_calls_on_each_route() {
    use symtn_dense::cost::CudaSmallFactorCosts;
    let engine = &mut symtn::CpuEngine::serial();
    type Cost = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

    fn measure<D: FactorPayload>(
        cuda: &mut symtn::CudaEngine,
        engine: &mut dyn symtn::Engine,
        leg: &GradedSpace<U1FusionRule>,
    ) -> Cost {
        let device = fixture::<U1FusionRule, D>(engine, leg, leg)
            .place(cuda)
            .unwrap();
        drop(
            device
                .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );

        let before = cuda_transfer_stats();
        drop(
            device
                .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
                .unwrap(),
        );
        let after = cuda_transfer_stats();
        (
            after.h2d_calls - before.h2d_calls,
            after.h2d_bytes - before.h2d_bytes,
            after.d2h_calls - before.d2h_calls,
            after.d2h_bytes - before.d2h_bytes,
            after.device_allocs - before.device_allocs,
            after.copy_calls - before.copy_calls,
            after.gemm_calls - before.gemm_calls,
            after.solver_calls - before.solver_calls,
            after.small_factor_launches - before.small_factor_launches,
        )
    }

    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    for route in [
        CudaSmallFactorCosts::ALL_KERNEL,
        CudaSmallFactorCosts::ALL_PER_BLOCK,
    ] {
        let cuda = &mut crate::common::cuda_engine();
        symtn_dense::set_cuda_small_factor_costs(cuda, Some(route));
        for (complex, real, name) in [
            (
                measure::<Complex64>(cuda, engine, &leg),
                measure::<f64>(cuda, engine, &leg),
                "c64/f64",
            ),
            (
                measure::<Complex32>(cuda, engine, &leg),
                measure::<f32>(cuda, engine, &leg),
                "c32/f32",
            ),
        ] {
            eprintln!("qr cost {name}: complex {complex:?} real {real:?}");
            assert_eq!(
                (complex.0, complex.1, complex.2, complex.4, complex.5),
                (real.0, real.1, real.2, real.4, real.5),
                "{name}: (h2d_calls, h2d_bytes, d2h_calls, device_allocs, copy_calls) \
                 must not depend on the field"
            );
            assert_eq!(
                (complex.6, complex.7, complex.8),
                (real.6, real.7, real.8),
                "{name}: (gemm_calls, solver_calls, small_factor_launches) \
                 must not depend on the field"
            );
            assert_eq!(
                complex.2, 1,
                "{name}: device QR downloads only its finite-input scalar"
            );
            assert!(real.7 + real.8 > 0, "{name}: vacuous cost");
        }
    }
}

// ---------------------------------------------------------------------------
// One compact factor plan for Host and CUDA
// ---------------------------------------------------------------------------

/// QR, SVD and EIGH of one multi-leg source against the Host at `D`.
///
/// The fixture has several coupled sectors of unequal shape, several codomain
/// trees per sector, a dual codomain leg, and coupled sectors present on only
/// one side (no region, so no route). The Host factor spaces and block
/// placements are the oracle for the device publication; the values compare
/// through the gauge-independent identities of the suites above. EIGH runs on
/// both `A A^H` (rank deficient: zero eigenvalues in every tall sector) and
/// `A A^H + 1` (full rank).
fn assert_shared_plan_matches_host<R, D>(
    engine: &mut dyn symtn::Engine,
    cuda: &mut symtn::CudaEngine,
    codomain: [&GradedSpace<R>; 2],
    domain: &GradedSpace<R>,
    seed: u64,
) where
    R: DeviceRule,
    D: FactorPayload,
{
    let source = TensorMap::<R, D>::rand_with_seed(engine, codomain, [domain], seed).unwrap();
    let terms = source.dense_data().unwrap().len().max(1);
    let norm = source.norm(engine).map(Into::<f64>::into).unwrap();
    let (mut largest, mut smallest) = (0.0_f64, f64::INFINITY);
    for entry in &source
        .svd_vals(engine, &codomain_axes(&source), &domain_axes(&source))
        .unwrap()
    {
        for &value in &entry.values {
            let value = value.into();
            largest = f64::max(largest, value);
            smallest = f64::min(smallest, value);
        }
    }
    assert!(
        smallest > 0.0,
        "the fixture [{}] must have full rank",
        D::NAME
    );
    let kappa = largest / smallest;
    let bound = tolerance::<D>(terms, norm, kappa);
    let device = source.place(cuda).unwrap();

    let Qr {
        q: host_q,
        r: host_r,
    } = source
        .qr_compact(engine, &codomain_axes(&source), &domain_axes(&source))
        .unwrap();
    let Qr { q, r } = device
        .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let (q, r) = (
        q.place(&mut symtn::CpuEngine::serial()).unwrap(),
        r.place(&mut symtn::CpuEngine::serial()).unwrap(),
    );
    assert_eq!(structure(&q), structure(&host_q), "plan qr q [{}]", D::NAME);
    assert_eq!(structure(&r), structure(&host_r), "plan qr r [{}]", D::NAME);
    numerics::assert_slices_close_scaled(
        &format!("plan qr q [{}]", D::NAME),
        q.dense_data().unwrap(),
        host_q.dense_data().unwrap(),
        terms,
        kappa,
    );
    numerics::assert_slices_close_scaled(
        &format!("plan qr r [{}]", D::NAME),
        r.dense_data().unwrap(),
        host_r.dense_data().unwrap(),
        terms,
        kappa,
    );
    let product = q.compose(engine, &r).unwrap();
    assert_residual(engine, &product, &source, bound, "plan qr reconstruction");

    let Svd {
        u: host_u,
        s: host_s,
        vh: host_vh,
    } = source
        .svd_compact(engine, &codomain_axes(&source), &domain_axes(&source))
        .unwrap();
    let Svd { u, s, vh } = device
        .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let (u, s, vh) = (
        u.place(&mut symtn::CpuEngine::serial()).unwrap(),
        s.place(&mut symtn::CpuEngine::serial()).unwrap(),
        vh.place(&mut symtn::CpuEngine::serial()).unwrap(),
    );
    assert_eq!(
        structure(&u),
        structure(&host_u),
        "plan svd u [{}]",
        D::NAME
    );
    assert_eq!(
        structure(&s),
        structure(&host_s),
        "plan svd s [{}]",
        D::NAME
    );
    assert_eq!(
        structure(&vh),
        structure(&host_vh),
        "plan svd vh [{}]",
        D::NAME
    );
    numerics::assert_slices_close_scaled(
        &format!("plan svd s [{}]", D::NAME),
        s.materialize(engine).unwrap().dense_data().unwrap(),
        host_s.materialize(engine).unwrap().dense_data().unwrap(),
        terms,
        kappa,
    );
    let s_payload = s.convert(engine).unwrap();
    let product = u
        .compose(engine, &s_payload)
        .unwrap()
        .compose(engine, &vh)
        .unwrap();
    assert_residual(engine, &product, &source, bound, "plan svd reconstruction");
    let source_adjoint = source.adjoint(engine).unwrap();

    let gram = source.compose(engine, &source_adjoint).unwrap();
    let identity =
        TensorMap::<R, D>::isomorphism(engine, gram.codomain().iter(), gram.domain().iter())
            .unwrap();
    let shifted = gram
        .axpby(engine, D::entry(1.0, 0.0), &identity, D::entry(1.0, 0.0))
        .unwrap();
    for (hermitian, what) in [(gram, "A A^H"), (shifted, "A A^H + 1")] {
        let terms = hermitian.dense_data().unwrap().len().max(1);
        let scale = hermitian.norm(engine).map(Into::<f64>::into).unwrap();
        let Eigh {
            d: host_d,
            v: host_v,
        } = hermitian
            .eigh_full(
                engine,
                &codomain_axes(&hermitian),
                &domain_axes(&hermitian),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        let hermitian_device = hermitian.place(cuda).unwrap();
        let Eigh { d, v } = hermitian_device
            .eigh_full(
                cuda,
                &codomain_axes(&hermitian_device),
                &domain_axes(&hermitian_device),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        let (d, v) = (
            d.place(&mut symtn::CpuEngine::serial()).unwrap(),
            v.place(&mut symtn::CpuEngine::serial()).unwrap(),
        );
        assert_eq!(
            structure(&d),
            structure(&host_d),
            "plan eigh d {what} [{}]",
            D::NAME
        );
        assert_eq!(
            structure(&v),
            structure(&host_v),
            "plan eigh v {what} [{}]",
            D::NAME
        );
        // Weyl: each eigenvalue moves by at most the backward error, so the
        // spectrum needs no conditioning factor even at a zero eigenvalue.
        numerics::assert_slices_close_scaled(
            &format!("plan eigh d {what} [{}]", D::NAME),
            d.materialize(engine).unwrap().dense_data().unwrap(),
            host_d.materialize(engine).unwrap().dense_data().unwrap(),
            terms,
            scale.max(1.0),
        );
        let v_adjoint = v.adjoint(engine).unwrap();
        let d_payload = d.convert(engine).unwrap();
        let product = v
            .compose(engine, &d_payload)
            .unwrap()
            .compose(engine, &v_adjoint)
            .unwrap();
        assert_residual(
            engine,
            &product,
            &hermitian,
            tolerance::<D>(terms, scale, 1.0),
            "plan eigh reconstruction",
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_factor_plan_publishes_the_host_spaces_at_every_payload() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    fn all_payloads<R: DeviceRule>(
        engine: &mut dyn symtn::Engine,
        cuda: &mut symtn::CudaEngine,
        codomain: [&GradedSpace<R>; 2],
        domain: &GradedSpace<R>,
    ) {
        assert_shared_plan_matches_host::<_, f64>(engine, cuda, codomain, domain, 17);
        assert_shared_plan_matches_host::<_, Complex64>(engine, cuda, codomain, domain, 17);
        assert_shared_plan_matches_host::<_, f32>(engine, cuda, codomain, domain, 17);
        assert_shared_plan_matches_host::<_, Complex32>(engine, cuda, codomain, domain, 17);
    }

    let u1 = Arc::new(U1FusionRule);
    let leg = |sectors: &[(i32, usize)]| {
        GradedSpace::new(
            Arc::clone(&u1),
            sectors
                .iter()
                .map(|&(q, degeneracy)| (charge(q.into()), degeneracy)),
        )
        .unwrap()
    };
    // Codomain `a (x) dual(b)` couples to {-2, -1, 0, 1}, sectors -1 and 0
    // through two trees each; the domain has {-1, 0, 2}. Only -1 and 0 form
    // regions, both tall and of unequal shape.
    let a = leg(&[(-1, 2), (0, 1), (1, 2)]);
    let b = leg(&[(0, 1), (1, 2)]).dual().unwrap();
    let c = leg(&[(-1, 3), (0, 2), (2, 1)]);
    all_payloads(engine, cuda, [&a, &b], &c);

    // SU(2): several trees per coupled sector with `dim(c) != 1`.
    let su2 = su2_leg_2_2();
    all_payloads(engine, cuda, [&su2, &su2], &su2);
}
