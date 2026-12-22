//! Real-device gate for `materialize` on CUDA tensors.
//!
//! The Host `materialize` is checked against independent oracles in
//! `typed_materialize.rs`. Here the device result must equal it bit for bit
//! (each entry is `[conj] x`, moved without arithmetic), allocate exactly one
//! device payload with no download, and own that payload: the device `*_into`, which
//! rejects a destination aliasing its source, accepts it, and the input is
//! unchanged.
//!
//! Run with `cargo test -p symtn --features cuda,cpu-faer --test \
//! integration typed_cuda_materialize:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use crate::su2::{su2_irrep, su2_rule};
use symtn::typed::Dest;

use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use symtn::expert::cuda_transfer_stats;
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, ProductSector, U1FusionRule, U1Irrep,
};
use symtn::typed::__network::NetworkReuseClass;
use symtn::typed::{GradedSpace, TensorMap};
use symtn::typed::{Runtime, TensorScalar};

/// Value classes compared exactly: each real or imaginary part is its bit
/// pattern, except that every NaN is one class. Tenferro's `conj` negates
/// with a float op and cuTENSOR's copy may canonicalize a NaN, so only
/// finite values, infinities and signed zeros are promised bit for bit.
trait Bits: TensorScalar + Copy {
    fn parts(self) -> [Option<u64>; 2];
    fn two() -> Self;
}

fn part_f64(value: f64) -> Option<u64> {
    (!value.is_nan()).then(|| value.to_bits())
}

fn part_f32(value: f32) -> Option<u64> {
    (!value.is_nan()).then(|| u64::from(value.to_bits()))
}

impl Bits for f64 {
    fn parts(self) -> [Option<u64>; 2] {
        [part_f64(self), Some(0)]
    }
    fn two() -> Self {
        2.0
    }
}

impl Bits for f32 {
    fn parts(self) -> [Option<u64>; 2] {
        [part_f32(self), Some(0)]
    }
    fn two() -> Self {
        2.0
    }
}

impl Bits for Complex64 {
    fn parts(self) -> [Option<u64>; 2] {
        [part_f64(self.re), part_f64(self.im)]
    }
    fn two() -> Self {
        Complex64::new(2.0, 0.0)
    }
}

impl Bits for Complex32 {
    fn parts(self) -> [Option<u64>; 2] {
        [part_f32(self.re), part_f32(self.im)]
    }
    fn two() -> Self {
        Complex32::new(2.0, 0.0)
    }
}

fn bits<D: Bits>(data: &[D]) -> Vec<[Option<u64>; 2]> {
    data.iter().map(|value| value.parts()).collect()
}

/// Device `materialize` of `host.place()` and of its lazy adjoint against
/// the Host results: bit-equal, one fresh payload, no payload upload, no
/// download, and for the adjoint one move-kernel launch for all blocks.
fn check<R, D>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    host: &TensorMap<R, D>,
    what: &str,
) where
    R: symtn::sector::MultiplicityFreeRigidSymbols<Scalar = f64>
        + symtn::sector::CheckedFusionAlgebra
        + symtn::sector::SectorCodec
        + symtn::sector::TypedSectorAdmission<Mode = symtn::sector::MultiplicityFreeAdmissionMode>
        + std::fmt::Debug,
    R::Mode: symtn::typed::TypedAdjointSpace<R>
        + symtn::typed::TypedTensorConstructionDispatch<R, D>
        + symtn::typed::TypedTensorTransformDispatch<R, D>
        + symtn::typed::TypedTensorModeDispatch<R, FacadeError = symtn::typed::Error>,
    D: Bits + symtn::typed::CudaPayload,
{
    assert!(host.subblock_count() >= 2, "{what}: multi-block fixture");
    let host_lazy = host.adjoint(engine).unwrap();
    let device = host.place(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    assert!(
        symtn::typed::__network::network_reuse_class(&lazy, false)
            == NetworkReuseClass::LazyAdjoint
    );

    // A chained input: an owned device copy (a `[len, 1]` gather output, not
    // the flat upload) and its lazy adjoint.
    let rechained = device.materialize(cuda).unwrap().adjoint(cuda).unwrap();
    for (input, expected, adjoint, case) in [
        (&device, host.materialize(engine).unwrap(), false, "owned"),
        (
            &lazy,
            host_lazy.materialize(engine).unwrap(),
            true,
            "adjoint",
        ),
        (
            &rechained,
            host_lazy.materialize(engine).unwrap(),
            true,
            "chained adjoint",
        ),
    ] {
        let before = cuda_transfer_stats();
        let owned = input.materialize(cuda).unwrap();
        let after = cuda_transfer_stats();
        // One output payload plus one upload, which the counters also charge
        // as an allocation: the owned copy's 8-byte gather index, or the
        // adjoint's move table. No download.
        assert_eq!(
            after.device_allocs - before.device_allocs,
            2,
            "{what} {case}"
        );
        assert_eq!(after.h2d_calls - before.h2d_calls, 1, "{what} {case}");
        assert_eq!(after.d2h_calls, before.d2h_calls, "{what} {case}");
        if adjoint {
            // Every block in one move-kernel launch, and no other kernel.
            assert_eq!(
                after.move_launches - before.move_launches,
                1,
                "{what} {case}"
            );
            assert_eq!(after.copy_calls, before.copy_calls, "{what} {case}");
            assert_eq!(
                after.elementwise_calls, before.elementwise_calls,
                "{what} {case}"
            );
            assert_eq!(after.gemm_calls, before.gemm_calls, "{what} {case}");
        } else {
            assert_eq!(after.h2d_bytes - before.h2d_bytes, 8, "{what} {case}");
        }

        assert!(
            symtn::typed::__network::network_reuse_class(&owned, false)
                == NetworkReuseClass::OwnedDense
        );
        assert_eq!(owned.placement(), input.placement(), "{what} {case}");
        assert!(std::ptr::eq(owned.provider(), input.provider()));
        let back = owned.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
        assert_eq!(
            back.codomain(),
            expected.codomain(),
            "{what} {case}: codomain"
        );
        assert_eq!(back.domain(), expected.domain(), "{what} {case}: domain");
        assert_eq!(
            bits(back.dense_data().unwrap()),
            bits(expected.dense_data().unwrap()),
            "{what} {case}: payload"
        );
    }
    // The owned copy is the input's bits.
    assert_eq!(
        bits(
            device
                .materialize(cuda)
                .unwrap()
                .place(&mut symtn::typed::CpuEngine::serial())
                .unwrap()
                .dense_data()
                .unwrap()
        ),
        bits(host.dense_data().unwrap()),
        "{what}: owned bits"
    );
    // The adjoint of the lazy adjoint materializes to the parent.
    let twice = lazy
        .adjoint(cuda)
        .unwrap()
        .materialize(cuda)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert_eq!(twice.codomain(), host.codomain(), "{what}: adjoint twice");
    assert_eq!(twice.domain(), host.domain(), "{what}: adjoint twice");
    assert_eq!(
        bits(twice.dense_data().unwrap()),
        bits(host.dense_data().unwrap()),
        "{what}: adjoint twice"
    );

    // Independence: the device overwrite rejects a destination that aliases
    // its source, so accepting the copy proves a fresh payload, and the
    // source keeps its values.
    let codomain: Vec<usize> = (0..host.codomain_rank()).collect();
    let domain: Vec<usize> = (host.codomain_rank()..host.rank()).collect();
    let mut destination = device.materialize(cuda).unwrap();
    device
        .permute_into(
            cuda,
            &codomain,
            &domain,
            Dest::scaled(&mut destination, D::two(), D::from_real(0.0)),
        )
        .unwrap();
    assert_eq!(
        bits(
            device
                .place(&mut symtn::typed::CpuEngine::serial())
                .unwrap()
                .dense_data()
                .unwrap()
        ),
        bits(host.dense_data().unwrap()),
        "{what}: input unchanged"
    );
    let mut alias = device.clone();
    assert!(matches!(
        device.permute_into(
            cuda,
            &codomain,
            &domain,
            Dest::scaled(&mut alias, D::two(), D::from_real(0.0))
        ),
        Err(symtn::typed::Error::DestinationShared)
    ));
}

fn fixtures<R, D>(
    cuda: &mut symtn::typed::CudaEngine,
    engine: &mut dyn symtn::typed::Engine,
    runtime: &Runtime,
    leg: &GradedSpace<R>,
    what: &str,
) where
    R: symtn::sector::MultiplicityFreeRigidSymbols<Scalar = f64>
        + symtn::sector::CheckedFusionAlgebra
        + symtn::sector::SectorCodec
        + symtn::sector::TypedSectorAdmission<Mode = symtn::sector::MultiplicityFreeAdmissionMode>
        + std::fmt::Debug,
    R::Mode: symtn::typed::TypedAdjointSpace<R>
        + symtn::typed::TypedTensorConstructionDispatch<R, D>
        + symtn::typed::TypedTensorTransformDispatch<R, D>
        + symtn::typed::TypedTensorModeDispatch<R, FacadeError = symtn::typed::Error>,
    D: Bits + symtn::typed::CudaPayload,
{
    let dual = leg.dual().unwrap();
    let square: TensorMap<R, D> =
        TensorMap::rand_with_seed(engine, runtime, [leg, &dual], [&dual, leg], 1545).unwrap();
    check(engine, cuda, &square, &format!("{what} 2<-2"));
    // nout != nin: the adjoint swaps unequal codomain and domain ranks.
    let uneven: TensorMap<R, D> =
        TensorMap::rand_with_seed(engine, runtime, [leg], [&dual, leg], 1546).unwrap();
    check(engine, cuda, &uneven, &format!("{what} 1<-2"));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_materialize_matches_host_with_one_fresh_payload() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 3),
        ],
    )
    .unwrap();
    let su2 = GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(su2_irrep(0), 2), (su2_irrep(1), 1), (su2_irrep(2), 2)],
    )
    .unwrap();
    let fz2_u1 = GradedSpace::try_new(
        Arc::new(
            symtn_sectors::ProductFusionRule::<_, _>::try_new(
                FermionParityFusionRule::new(),
                U1FusionRule,
            )
            .unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                1,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                2,
            ),
        ],
    )
    .unwrap();
    fixtures::<_, f64>(cuda, engine, &runtime, &u1, "U1/f64");
    fixtures::<_, Complex64>(cuda, engine, &runtime, &u1, "U1/c64");
    fixtures::<_, f64>(cuda, engine, &runtime, &su2, "SU2/f64");
    fixtures::<_, Complex64>(cuda, engine, &runtime, &su2, "SU2/c64");
    fixtures::<_, f64>(cuda, engine, &runtime, &fz2_u1, "fZ2xU1/f64");
    fixtures::<_, Complex64>(cuda, engine, &runtime, &fz2_u1, "fZ2xU1/c64");
    fixtures::<_, f32>(cuda, engine, &runtime, &u1, "U1/f32");
    fixtures::<_, Complex32>(cuda, engine, &runtime, &u1, "U1/c32");
    fixtures::<_, Complex32>(cuda, engine, &runtime, &su2, "SU2/c32");

    // Values a unit-operand contraction would change: complex infinities,
    // and signed zeros in either part. The owned copy and the adjoint
    // must match the Host bit for bit.
    let specials = [
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(0.0, f64::NEG_INFINITY),
        Complex64::new(-0.0, 1.0),
        Complex64::new(2.0, -0.0),
        Complex64::new(-0.0, -0.0),
        Complex64::new(f64::INFINITY, f64::INFINITY),
        Complex64::new(-3.5, 0.25),
    ];
    let dual = u1.dual().unwrap();
    let mut next = 0;
    let special: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&u1, &dual], [&dual, &u1], |_, _| {
            next += 1;
            specials[next % specials.len()]
        })
        .unwrap();
    check(engine, cuda, &special, "U1/c64 specials");
    // The Host oracle itself conjugates exactly.
    let host_adjoint = special
        .adjoint(engine)
        .unwrap()
        .materialize(engine)
        .unwrap();
    assert!(host_adjoint
        .dense_data()
        .unwrap()
        .iter()
        .any(|v| v.re.is_infinite() && v.im == 0.0 && v.im.is_sign_negative()));

    // A NaN imaginary (and real) part stays NaN; only its bits are free.
    let nans = [
        Complex64::new(1.5, f64::NAN),
        Complex64::new(f64::NAN, -2.0),
        Complex64::new(-0.0, 0.5),
        Complex64::new(3.0, -f64::NAN),
    ];
    let mut next = 0;
    let nan: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&u1, &dual], [&dual, &u1], |_, _| {
            next += 1;
            nans[next % nans.len()]
        })
        .unwrap();
    check(engine, cuda, &nan, "U1/c64 NaN");
    let device_adjoint = nan
        .place(cuda)
        .unwrap()
        .adjoint(cuda)
        .unwrap()
        .materialize(cuda)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert!(device_adjoint
        .dense_data()
        .unwrap()
        .iter()
        .any(|v| v.im.is_nan() && v.re == 1.5));
    assert!(device_adjoint
        .dense_data()
        .unwrap()
        .iter()
        .any(|v| v.re.is_nan() && v.im == 2.0));
}

/// Bytes the device `materialize` of `host`'s lazy adjoint uploads, after
/// [`check`] has compared its bits with the Host.
fn adjoint_upload<D>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    host: &TensorMap<U1FusionRule, D>,
    what: &str,
) -> u64
where
    D: Bits + symtn::typed::CudaPayload,
    <U1FusionRule as symtn::sector::TypedSectorAdmission>::Mode:
        symtn::typed::TypedTensorConstructionDispatch<U1FusionRule, D>
            + symtn::typed::TypedTensorTransformDispatch<U1FusionRule, D>,
{
    check(engine, cuda, host, what);
    let lazy = host.place(cuda).unwrap().adjoint(cuda).unwrap();
    let before = cuda_transfer_stats();
    lazy.materialize(cuda).unwrap();
    cuda_transfer_stats().h2d_bytes - before.h2d_bytes
}

/// The adjoint's one upload is its move table, which depends on the block
/// structure and not on the element count: two `[V] ← [V*, V]` tensors with
/// the same sectors and degeneracies 32–34 against 64–70 upload the same
/// bytes, real and complex. Every axis of every block spans a whole
/// 32-element tile side, so each rank-3 block takes the move kernel's
/// transposed tile (one segment per block) and matches the Host bit for bit
/// there, conjugation included.
#[test]
#[ignore = "requires a real CUDA device"]
fn adjoint_upload_independent_of_size() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let leg = |dims: [usize; 3]| {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            [
                (U1Irrep::new(-1).unwrap(), dims[0]),
                (U1Irrep::new(0).unwrap(), dims[1]),
                (U1Irrep::new(1).unwrap(), dims[2]),
            ],
        )
        .unwrap()
    };
    let (small, large) = (leg([32, 33, 34]), leg([64, 65, 70]));
    let real = |leg: &GradedSpace<U1FusionRule>, engine: &mut symtn::typed::CpuEngine| {
        TensorMap::<_, f64>::rand_with_seed(
            engine,
            &runtime,
            [leg],
            [&leg.dual().unwrap(), leg],
            1547,
        )
        .unwrap()
    };
    let complex = |leg: &GradedSpace<U1FusionRule>, engine: &mut symtn::typed::CpuEngine| {
        TensorMap::<_, Complex64>::rand_with_seed(
            engine,
            &runtime,
            [leg],
            [&leg.dual().unwrap(), leg],
            1548,
        )
        .unwrap()
    };
    let (a, b) = (real(&small, engine), real(&large, engine));
    assert_eq!(
        adjoint_upload(engine, cuda, &a, "U1/f64 small"),
        adjoint_upload(engine, cuda, &b, "U1/f64 large"),
    );
    let (a, b) = (complex(&small, engine), complex(&large, engine));
    assert_eq!(
        adjoint_upload(engine, cuda, &a, "U1/c64 small"),
        adjoint_upload(engine, cuda, &b, "U1/c64 large"),
    );
}
