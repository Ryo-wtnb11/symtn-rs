//! `convert` on CUDA and Mixed storage holds the Host conversion's elements
//! for every `PayloadConversion` pair, and keeps the storage (and, on
//! Mixed, the residency).
//!
//! Every comparison is bitwise: conversion is data movement.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration convert_storage_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use num_complex::{Complex32, Complex64};
use symtn::sector::U1FusionRule;
use symtn::typed::{CpuEngine, CudaStorage, Runtime, TensorMap};

use crate::fixtures::{alternating, hetero};
use crate::legs::u1_leg;

/// The Host fixture of dtype `$from`, its CUDA and Mixed placements, each
/// converted to `$to` and gathered back to the Host.
macro_rules! check_pair {
    ($from:ty => $to:ty, $seed:expr) => {{
        let cpu = &mut CpuEngine::serial();
        let mut hx = hetero();
        let leg = u1_leg(&[(-1, 2), (0, 3), (1, 1), (2, 4)]);
        let x: TensorMap<U1FusionRule, $from> =
            TensorMap::rand_with_seed(cpu, &Runtime::new(), [&leg, &leg], [&leg], $seed).unwrap();
        let want = x.convert::<$to>(cpu).unwrap();
        let want = want.dense_data().unwrap();

        let device: TensorMap<U1FusionRule, $from, CudaStorage<$from>> =
            x.place(hx.cuda_mut(0).unwrap()).unwrap();
        let got: TensorMap<U1FusionRule, $to, CudaStorage<$to>> =
            device.convert::<$to>(hx.cuda_mut(0).unwrap()).unwrap();
        assert_eq!(got.place(cpu).unwrap().dense_data().unwrap(), want, "CUDA");

        let mixed = x.place(&mut hx.by(alternating)).unwrap();
        let got = mixed.convert::<$to>(&mut hx).unwrap();
        assert_eq!(got.residency(), mixed.residency());
        assert_eq!(got.place(cpu).unwrap().dense_data().unwrap(), want, "Mixed");

        // A lazy adjoint converts to the owned conversion of its adjoint.
        let want = x.adjoint(cpu).unwrap().convert::<$to>(cpu).unwrap();
        let lazy = device.adjoint(hx.cuda_mut(0).unwrap()).unwrap();
        let got = lazy.convert::<$to>(hx.cuda_mut(0).unwrap()).unwrap();
        assert_eq!(
            got.place(cpu).unwrap().dense_data().unwrap(),
            want.dense_data().unwrap(),
            "CUDA lazy adjoint"
        );
        let lazy = mixed.adjoint(&mut hx).unwrap();
        let got = lazy.convert::<$to>(&mut hx).unwrap();
        assert_eq!(
            got.place(cpu).unwrap().dense_data().unwrap(),
            want.dense_data().unwrap(),
            "Mixed lazy adjoint"
        );
    }};
}

#[test]
#[ignore = "needs CUDA"]
fn convert_matches_host() {
    check_pair!(f32 => f64, 1);
    check_pair!(f32 => Complex32, 2);
    check_pair!(f32 => Complex64, 3);
    check_pair!(f64 => Complex64, 4);
    check_pair!(Complex32 => Complex64, 5);
    check_pair!(f64 => f32, 6);
    check_pair!(Complex64 => Complex32, 7);
    check_pair!(f32 => f32, 8);
    check_pair!(f64 => f64, 9);
    check_pair!(Complex32 => Complex32, 10);
    check_pair!(Complex64 => Complex64, 11);
}
