//! Device tree transforms through symtn's move kernel, against the Host
//! replay of the same public call, in every payload dtype: U(1) at rank ten
//! (a baked geometry wider than eight axes), fZ2 × U(1) (fermionic signs),
//! and SU(2) (recoupling blocks, recoupled in the kernel or packed,
//! multiplied by a GEMM and scattered, and both in one replay), overwriting
//! and accumulating. Abelian overwrites are compared bit for bit — every
//! element is one copy or one IEEE multiply in the Host's order — and
//! recoupling and accumulation to the dtype's tolerance.
//!
//! The SU(3) outer-multiplicity twin is `typed_cuda_checked_generic`'s
//! transform gate (`cgc-gen`); the encoding of the table and the item list
//! against the Host replay run without a device in `symtn-dense` and
//! `symtn-operations`.
//!
//! Run with `cargo test -p symtn --no-default-features --features
//! cuda,cpu-faer --test integration typed_cuda_move_kernel:: -- --ignored` on
//! a CUDA host.

#![cfg(feature = "cuda")]

use crate::common::{DevicePayload, DeviceRule};
use crate::contract_cases::fermion_u1;
use crate::legs::{su2_leg_2_2_1, u1_leg};
use crate::numerics;
use num_complex::{Complex32, Complex64};
use symtn::expert::cuda_transfer_stats;
use symtn::typed::{CpuEngine, Dest, Engine, GradedSpace, Runtime, TensorMap};

/// Bit patterns, every NaN folded to one (generated NaN bits differ between
/// the Host and the device).
fn bits<D: DevicePayload>(data: &[D]) -> Vec<[u64; 2]> {
    let fold = |x: f64| {
        if x.is_nan() {
            f64::NAN.to_bits()
        } else {
            x.to_bits()
        }
    };
    data.iter()
        .map(|value| {
            let (re, im) = value.parts();
            [fold(re), fold(im)]
        })
        .collect()
}

struct Case<'a, R> {
    what: &'a str,
    codomain: Vec<&'a GradedSpace<R>>,
    domain: Vec<&'a GradedSpace<R>>,
    axes: (&'a [usize], &'a [usize]),
    exact: bool,
}

fn check<R: DeviceRule, D: DevicePayload>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    case: &Case<'_, R>,
) {
    let what = format!("{} {}", case.what, D::NAME);
    let (codomain_axes, domain_axes) = case.axes;
    let runtime = Runtime::new();
    let host: TensorMap<R, D> = TensorMap::rand_with_seed(
        cpu,
        &runtime,
        case.codomain.iter().copied(),
        case.domain.iter().copied(),
        17,
    )
    .unwrap();
    let terms = host.dense_data().unwrap().len();
    let device = host.place(cuda).unwrap();

    let want = host.permute(cpu, codomain_axes, domain_axes).unwrap();
    let got = device
        .permute(cuda, codomain_axes, domain_axes)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let (got, want_data) = (got.dense_data().unwrap(), want.dense_data().unwrap());
    if case.exact {
        assert_eq!(bits(got), bits(want_data), "{what}: overwrite bits");
    } else {
        numerics::assert_slices_close(&format!("{what}: overwrite"), got, want_data, terms);
    }

    let (alpha, one) = (D::entry(-0.75, 0.5), D::entry(1.0, 0.0));
    let start = want.scale(cpu, D::entry(0.5, -0.25)).unwrap();
    let mut expected = start.scale(cpu, one).unwrap();
    host.permute_into(
        cpu,
        codomain_axes,
        domain_axes,
        Dest::scaled(&mut expected, alpha, one),
    )
    .unwrap();
    let mut destination = start.place(cuda).unwrap();
    device
        .permute_into(
            cuda,
            codomain_axes,
            domain_axes,
            Dest::scaled(&mut destination, alpha, one),
        )
        .unwrap();
    numerics::assert_slices_close(
        &format!("{what}: accumulate"),
        destination
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        expected.dense_data().unwrap(),
        terms,
    );
}

fn every_dtype<R: DeviceRule>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    case: &Case<'_, R>,
) {
    check::<R, f32>(cpu, cuda, case);
    check::<R, f64>(cpu, cuda, case);
    check::<R, Complex32>(cpu, cuda, case);
    check::<R, Complex64>(cpu, cuda, case);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_permutes_match_the_host_in_every_dtype() {
    let cpu = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();

    // Every leg has extent 2 in each sector, so no axis of a block fuses
    // away and the permutation below keeps all ten.
    let u1 = u1_leg(&[(0, 2), (1, 2)]);
    every_dtype(
        cpu,
        cuda,
        &Case {
            what: "U(1) rank 10",
            codomain: vec![&u1; 5],
            domain: vec![&u1; 5],
            axes: (&[9, 2, 7, 0, 5], &[4, 1, 8, 3, 6]),
            exact: true,
        },
    );
    let fermion = fermion_u1();
    every_dtype(
        cpu,
        cuda,
        &Case {
            what: "fZ2 x U(1)",
            codomain: vec![&fermion; 2],
            domain: vec![&fermion; 2],
            axes: (&[1, 3], &[0, 2]),
            exact: true,
        },
    );
    let su2 = su2_leg_2_2_1();
    every_dtype(
        cpu,
        cuda,
        &Case {
            what: "SU(2)",
            codomain: vec![&su2; 2],
            domain: vec![&su2; 2],
            axes: (&[0, 2], &[1, 3]),
            exact: false,
        },
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_recoupling_matches_the_host_on_every_route() {
    // What: SU(2) recoupling blocks of 2 to 5 trees per side, recoupled in
    // the kernel, through the GEMM route, and both in one replay (the blocks
    // above 64 multiply-adds buffered), match the Host in every dtype.
    let cpu = &mut CpuEngine::serial();
    let su2 = su2_leg_2_2_1();
    let mut all_buffered = None;
    for (route, costs) in crate::common::recoupling_routes(64.0) {
        let cuda = &mut crate::common::routed_cuda_engine(costs);
        let what = format!("SU(2) rank 6, {route}");
        let before = cuda_transfer_stats().gemm_calls;
        every_dtype(
            cpu,
            cuda,
            &Case {
                what: &what,
                codomain: vec![&su2; 3],
                domain: vec![&su2; 3],
                axes: (&[0, 4, 2], &[5, 1, 3]),
                exact: false,
            },
        );
        let gemms = cuda_transfer_stats().gemm_calls - before;
        crate::common::assert_recoupling_route(&what, route, gemms, all_buffered);
        if route == "all buffered" {
            all_buffered = Some(gemms);
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn in_kernel_recoupling_is_deterministic_and_keeps_the_hosts_non_finite_elements() {
    // What: each recoupled element is summed by one thread in a fixed order,
    // so two replays agree bit for bit; and a non-finite source element
    // reaches exactly the elements it reaches on the Host — every tree of its
    // block, zero recoupling entries included — so no element turns finite
    // or non-finite by the route.
    let cpu = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let su2 = su2_leg_2_2_1();
    let runtime = Runtime::new();
    let mut element = 0usize;
    let host: TensorMap<_, Complex64> =
        TensorMap::from_subblock_fn(cpu, &runtime, [&su2, &su2], [&su2, &su2], |_, _| {
            element += 1;
            match element {
                7 => Complex64::new(f64::NAN, 0.0),
                19 => Complex64::new(0.0, f64::INFINITY),
                k => Complex64::new(k as f64 * 0.125 - 3.0, 1.0 - k as f64 * 0.0625),
            }
        })
        .unwrap();
    let device = host.place(cuda).unwrap();
    let axes: (&[usize], &[usize]) = (&[0, 2], &[1, 3]);
    let first = device
        .permute(cuda, axes.0, axes.1)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let second = device
        .permute(cuda, axes.0, axes.1)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert_eq!(
        bits(first.dense_data().unwrap()),
        bits(second.dense_data().unwrap()),
        "two replays of one structure"
    );
    let want = host.permute(cpu, axes.0, axes.1).unwrap();
    let finite = |data: &[Complex64]| data.iter().map(|z| z.is_finite()).collect::<Vec<_>>();
    let got = finite(first.dense_data().unwrap());
    assert_eq!(got, finite(want.dense_data().unwrap()));
    assert!(
        got.iter().any(|f| !f),
        "the non-finite source reached the output"
    );
}

/// Move-kernel launches of one warm `permute`.
fn warm_launches<R: DeviceRule>(
    cpu: &mut dyn Engine,
    cuda: &mut symtn::typed::CudaEngine,
    codomain: &[&GradedSpace<R>],
    domain: &[&GradedSpace<R>],
    axes: (&[usize], &[usize]),
) -> u64 {
    let runtime = Runtime::new();
    let host: TensorMap<R, f64> = TensorMap::rand_with_seed(
        cpu,
        &runtime,
        codomain.iter().copied(),
        domain.iter().copied(),
        5,
    )
    .unwrap();
    let device = host.place(cuda).unwrap();
    drop(device.permute(cuda, axes.0, axes.1).unwrap());
    let before = cuda_transfer_stats();
    drop(device.permute(cuda, axes.0, axes.1).unwrap());
    let after = cuda_transfer_stats();
    assert_eq!(
        (
            after.h2d_calls - before.h2d_calls,
            after.copy_calls - before.copy_calls,
            after.elementwise_calls - before.elementwise_calls,
            after.gemm_calls - before.gemm_calls,
        ),
        (0, 0, 0, 0),
        "a warm permute uploads nothing and submits no per-block move or GEMM"
    );
    after.move_launches - before.move_launches
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_device_permute_is_one_launch_per_entry_whatever_its_block_count() {
    // What: an abelian permute is one move-entry launch for a handful of
    // blocks and for hundreds alike; a recoupling permute whose blocks the
    // device recouples in the kernel adds one recouple-entry launch beside
    // the move entry's (its single-tree blocks), with no GEMM.
    let cpu = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let u1 = u1_leg(&[(0, 2), (1, 2)]);
    let small = warm_launches(cpu, cuda, &[&u1, &u1], &[&u1, &u1], (&[1, 3], &[0, 2]));
    let large = warm_launches(
        cpu,
        cuda,
        &[&u1; 5],
        &[&u1; 5],
        (&[9, 2, 7, 0, 5], &[4, 1, 8, 3, 6]),
    );
    assert_eq!((small, large), (1, 1));
    let su2 = su2_leg_2_2_1();
    assert_eq!(
        warm_launches(cpu, cuda, &[&su2, &su2], &[&su2, &su2], (&[0, 2], &[1, 3])),
        2
    );
}
