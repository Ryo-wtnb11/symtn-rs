//! Singular values and Hermitian eigenvalues have the payload's real dtype
//! on every storage, and an explicit `convert` carries them back to a
//! product with the vectors. Annotations assert the dtypes; the values are
//! read off the fixtures.
//!
//! Run the device cases with `cargo test -p symtn --no-default-features
//! --features cuda,cpu-faer --test integration spectrum_dtype:: --
//! --ignored` on a CUDA host.

use num_complex::{Complex32, Complex64};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, HermitianTol, Runtime, Svd, TensorMap, Truncation};

use crate::legs::u1_leg;
use crate::numerics;

const TERMS: usize = 4;

/// `$value` as a payload.
macro_rules! real {
    ($d:ty, $value:expr) => {
        <$d as symtn::typed::FactorScalar>::from_real($value)
    };
}

/// `[[0, upper], [lower, 0]]` in each sector of charges 0 and 1.
macro_rules! corners {
    ($cpu:ident, $d:ty, $values:expr) => {{
        let leg = u1_leg(&[(0, 2), (1, 2)]);
        let values: [($d, $d); 2] = $values;
        let t: TensorMap<U1FusionRule, $d> =
            TensorMap::from_subblock_fn($cpu, &Runtime::new(), [&leg], [&leg], |trees, index| {
                let (upper, lower) =
                    values[usize::from(*trees.coupled() == U1Irrep::new(1).unwrap())];
                match *index {
                    [0, 1] => upper,
                    [1, 0] => lower,
                    _ => real!($d, 0.0),
                }
            })
            .unwrap();
        t
    }};
}

/// Singular values `4, 3` in charge 0 and `2, 1` in charge 1.
macro_rules! general {
    ($cpu:ident, $d:ty, $phase:expr) => {
        corners!(
            $cpu,
            $d,
            [
                ($phase * real!($d, 3.0), real!($d, 4.0)),
                ($phase, real!($d, 2.0)),
            ]
        )
    };
}

/// Eigenvalues `-2, 2` in charge 0 and `-1, 1` in charge 1.
macro_rules! hermitian {
    ($cpu:ident, $d:ty, $phase:expr) => {
        corners!(
            $cpu,
            $d,
            [
                ($phase * real!($d, 2.0), real!($d, 2.0) / $phase),
                ($phase, real!($d, 1.0) / $phase),
            ]
        )
    };
}

/// The values of `$spectra`, whose dtype is `$real`, are `$want` by sector.
macro_rules! assert_spectra {
    ($what:expr, $spectra:expr, $real:ty, $want:expr) => {{
        let spectra = $spectra;
        let want: [&[$real]; 2] = $want;
        assert_eq!(spectra.len(), 2, "{}", $what);
        for entry in &spectra {
            let values: &Vec<$real> = &entry.values;
            let want = want[usize::from(entry.sector == U1Irrep::new(1).unwrap())];
            numerics::assert_slices_close($what, values, want, TERMS);
        }
    }};
}

#[test]
fn host_spectra_are_real_at_every_payload_dtype() {
    macro_rules! check {
        ($d:ty, $real:ty, $phase:expr) => {{
            let cpu = &mut CpuEngine::serial();
            let a = general!(cpu, $d, $phase);
            let sigma: [&[$real]; 2] = [&[4.0, 3.0], &[2.0, 1.0]];
            let s: TensorMap<U1FusionRule, $real> = a.svd_compact(cpu, &[0], &[1]).unwrap().s;
            assert_spectra!("svd_compact", s.diagview(cpu).unwrap(), $real, sigma);
            let s: TensorMap<U1FusionRule, $real> = a.svd_full(cpu, &[0], &[1]).unwrap().s;
            assert_spectra!("svd_full", s.diagview(cpu).unwrap(), $real, sigma);
            assert_spectra!(
                "svd_vals",
                a.svd_vals(cpu, &[0], &[1]).unwrap(),
                $real,
                sigma
            );
            let (Svd { s, .. }, found) =
                a.svd_trunc(cpu, &[0], &[1], &Truncation::rank(3)).unwrap();
            let s: TensorMap<U1FusionRule, $real> = s;
            assert_spectra!(
                "svd_trunc",
                s.diagview(cpu).unwrap(),
                $real,
                [&[4.0, 3.0], &[2.0]]
            );
            numerics::assert_close("svd_trunc error", found.error as $real, 1.0, TERMS);

            let h = hermitian!(cpu, $d, $phase);
            let lambda: [&[$real]; 2] = [&[-2.0, 2.0], &[-1.0, 1.0]];
            let tol = HermitianTol::DEFAULT;
            let d: TensorMap<U1FusionRule, $real> = h.eigh_full(cpu, &[0], &[1], tol).unwrap().d;
            assert_spectra!("eigh_full", d.diagview(cpu).unwrap(), $real, lambda);
            assert_spectra!(
                "eigh_vals",
                h.eigh_vals(cpu, &[0], &[1], tol).unwrap(),
                $real,
                lambda
            );
        }};
    }
    check!(f32, f32, 1.0_f32);
    check!(f64, f64, 1.0_f64);
    check!(Complex32, f32, Complex32::I);
    check!(Complex64, f64, Complex64::I);
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::fixtures::{alternating, hetero};
    use symtn::typed::{CudaStorage, Eigh, Mixed};

    /// On `$cx`'s storage `$storage`, the spectra are real and the
    /// `convert`ed products rebuild the fixtures.
    macro_rules! check {
        ($cx:expr, $target:expr, $storage:ident, $d:ty, $real:ty) => {{
            let cpu = &mut CpuEngine::serial();
            let a = general!(cpu, $d, <$d>::I);
            let on = a.place($target).unwrap();
            let Svd { u, s, vh } = on.svd_compact($cx, &[0], &[1]).unwrap();
            let s: TensorMap<U1FusionRule, $real, $storage<$real>> = s;
            let host_s = s.place(cpu).unwrap();
            assert_spectra!(
                "svd_compact",
                host_s.diagview(cpu).unwrap(),
                $real,
                [&[4.0, 3.0], &[2.0, 1.0]]
            );
            let s = s.convert::<$d>($cx).unwrap();
            let rebuilt = u.compose($cx, &s).unwrap().compose($cx, &vh).unwrap();
            numerics::assert_slices_close(
                "u s vh",
                rebuilt.place(cpu).unwrap().dense_data().unwrap(),
                a.dense_data().unwrap(),
                TERMS,
            );

            let h = hermitian!(cpu, $d, <$d>::I);
            let on = h.place($target).unwrap();
            let Eigh { d, v } = on
                .eigh_full($cx, &[0], &[1], HermitianTol::DEFAULT)
                .unwrap();
            let d: TensorMap<U1FusionRule, $real, $storage<$real>> = d;
            let host_d = d.place(cpu).unwrap();
            assert_spectra!(
                "eigh_full",
                host_d.diagview(cpu).unwrap(),
                $real,
                [&[-2.0, 2.0], &[-1.0, 1.0]]
            );
            let d = d.convert::<$d>($cx).unwrap();
            let vh = v.adjoint($cx).unwrap();
            let rebuilt = v.compose($cx, &d).unwrap().compose($cx, &vh).unwrap();
            numerics::assert_slices_close(
                "v d vh",
                rebuilt.place(cpu).unwrap().dense_data().unwrap(),
                h.dense_data().unwrap(),
                TERMS,
            );
        }};
    }

    #[test]
    #[ignore = "needs CUDA"]
    fn device_spectra_are_real_and_convert_back() {
        let cuda = &mut crate::common::cuda_engine();
        check!(cuda, cuda, CudaStorage, Complex32, f32);
        check!(cuda, cuda, CudaStorage, Complex64, f64);
    }

    #[test]
    #[ignore = "needs CUDA"]
    fn mixed_spectra_are_real_and_convert_back() {
        let mut hx = hetero();
        check!(&mut hx, &mut hx.by(alternating), Mixed, Complex32, f32);
        check!(&mut hx, &mut hx.by(alternating), Mixed, Complex64, f64);
    }
}
