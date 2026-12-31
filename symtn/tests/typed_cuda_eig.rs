//! Device gates of `eig_full`, `eig_vals` and `eig_trunc`, of a tensor and of a
//! stack, at every payload.
//!
//! Every block is `P T P⁻¹` with an integer unit lower triangular `P` and a
//! (quasi-)triangular `T` of small dyadic numbers, times `1/4 + i` for a
//! complex payload, so it is exact at every payload and its spectrum is read off `T`.
//! The factors are placed on the Host and checked there against that spectrum
//! and the definition: `t v = v d`, unit columns, the largest-entry gauge.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration typed_cuda_eig:: -- --ignored`.

#![cfg(feature = "cuda")]

use num_complex::{Complex32, Complex64};
use symtn::bounds::{AdvancedLinalgScalar, CudaFactorizationPayload, FactorScalar};
use symtn::error::BatchError;
use symtn::expert::cuda_transfer_stats;
use symtn::sector::{U1Irrep, U1};
use symtn::{CpuEngine, CudaEngine, CudaStorage, Eig, Error, StackedTensor, Tensor, Truncation};

use crate::common::{cuda_engine, DevicePayload};
use crate::legs::u1_leg;

type Host<D> = Tensor<U1, D>;
type Device<D> = Tensor<U1, D, CudaStorage<D>>;
type Factors<D> = Eig<Device<<D as FactorScalar>::Eig>>;

trait EigPayload:
    DevicePayload + CudaFactorizationPayload + AdvancedLinalgScalar + FactorScalar<Eig: DevicePayload>
{
}
impl EigPayload for f32 {}
impl EigPayload for f64 {}
impl EigPayload for Complex32 {}
impl EigPayload for Complex64 {}

/// A diagonal block of `T`: an eigenvalue, or `re ± i im`.
#[derive(Clone, Copy)]
enum Part {
    Real(f64),
    Pair(f64, f64),
}
use Part::{Pair, Real};

/// `P T P⁻¹`, row by row; equal neighbours in `parts` make a Jordan block.
fn matrix(parts: &[Part]) -> Vec<Vec<f64>> {
    let n = parts
        .iter()
        .map(|p| if matches!(p, Real(_)) { 1 } else { 2 })
        .sum();
    let mut t = vec![vec![0.0; n]; n];
    let mut at = 0;
    for part in parts {
        match *part {
            Real(value) => t[at][at] = value,
            Pair(re, im) => {
                (t[at][at], t[at][at + 1]) = (re, -im);
                (t[at + 1][at], t[at + 1][at + 1]) = (im, re);
                at += 1;
            }
        }
        at += 1;
        if at < n {
            t[at - 1][at] = 1.0;
        }
    }
    // `P` is all ones on and below the diagonal, `P⁻¹` its differences.
    for row in 1..n {
        for col in 0..n {
            t[row][col] += t[row - 1][col];
        }
    }
    for row in &mut t {
        for col in 0..n - 1 {
            row[col] -= row[col + 1];
        }
    }
    t
}

/// What multiplies the real matrix of a fixture.
fn factor<D: EigPayload>() -> Complex64 {
    match D::NAME {
        "f32" | "f64" => Complex64::ONE,
        // Turns a conjugate pair into two values with different real parts.
        _ => Complex64::new(0.25, 1.0),
    }
}

/// The eigenvalues in the published order, ascending `(re, im)`.
fn spectrum<D: EigPayload>(parts: &[Part]) -> Vec<Complex64> {
    let of = |part: &Part| match *part {
        Real(value) => vec![Complex64::new(value, 0.0)],
        Pair(re, im) => vec![Complex64::new(re, im), Complex64::new(re, -im)],
    };
    let mut values: Vec<_> = parts
        .iter()
        .flat_map(of)
        .map(|x| x * factor::<D>())
        .collect();
    values.sort_by(|a, b| (a.re, a.im).partial_cmp(&(b.re, b.im)).unwrap());
    values
}

/// Two sectors of one order and one of order 1; each member has its own
/// spectra.
fn separated(member: usize) -> [Vec<Part>; 3] {
    let shift = member as f64;
    [
        vec![Real(-3.0), Pair(1.0, 2.0 + shift), Real(6.0)],
        vec![Pair(-2.0, 1.0), Pair(5.0, 1.5 + shift)],
        vec![Real(0.5 - shift)],
    ]
}

fn tensor<D: EigPayload>(sectors: &[Vec<Part>; 3]) -> Host<D> {
    let blocks = [0, 1, 2].map(|charge| matrix(&sectors[charge]));
    let leg = u1_leg(&[0, 1, 2].map(|charge| (charge as i32, blocks[charge].len())));
    let place = |sector: &U1Irrep| (0..3).find(|&c| U1Irrep::new(c as i32).unwrap() == *sector);
    Tensor::from_subblock_fn(&mut CpuEngine::serial(), [&leg], [&leg], |trees, index| {
        let value = blocks[place(trees.coupled()).unwrap()][index[0]][index[1]] * factor::<D>();
        D::entry(value.re, value.im)
    })
    .unwrap()
}

fn wide<D: crate::common::Payload>(t: &Host<D>) -> Vec<(U1Irrep, usize, Vec<Complex64>)> {
    let widen = |x: D| Complex64::new(x.parts().0, x.parts().1);
    t.blocks()
        .unwrap()
        .map(|(sector, block)| {
            let (rows, cols) = (block.rows(), block.cols());
            let entries = (0..cols).flat_map(|c| (0..rows).map(move |r| (r, c)));
            let data = entries.map(|(r, c)| widen(block.get(r, c).unwrap()));
            (sector, rows, data.collect())
        })
        .collect()
}

/// `d`, `v` and `values` are the eigendecomposition of `t`; `near` bounds the
/// distance of an eigenvalue to its own.
fn check<D: EigPayload>(
    what: &str,
    t: &Host<D>,
    sectors: &[Vec<Part>; 3],
    (d, v): (&Host<D::Eig>, &Host<D::Eig>),
    values: &[Vec<Complex64>],
    near: f64,
) {
    assert_eq!(v.codomain(), t.codomain(), "{what}: codomain of v");
    assert_eq!(v.domain(), d.codomain(), "{what}: bond");
    assert_eq!(d.domain(), d.codomain(), "{what}: d is an endomorphism");
    let (t, d, v) = (wide(t), wide(d), wide(v));
    assert_eq!([t.len(), d.len(), v.len(), values.len()], [3; 4], "{what}");
    for charge in 0..3 {
        let ((sector, n, a), (_, _, d), (_, _, v)) = (&t[charge], &d[charge], &v[charge]);
        assert_eq!(*sector, U1Irrep::new(charge as i32).unwrap());
        let n = *n;
        let scale = a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let own: Vec<_> = (0..n).map(|k| d[k * (n + 1)]).collect();
        for (got, want) in [&own, &values[charge]].into_iter().flat_map(|got| {
            assert_eq!(got.len(), n);
            got.iter().zip(spectrum::<D>(&sectors[charge]))
        }) {
            assert!(
                (got - want).norm() <= near,
                "{what}: sector {charge}: {got} vs {want}"
            );
        }
        for column in 0..n {
            let vector = &v[n * column..][..n];
            for row in 0..n {
                assert!(
                    row == column || d[row + n * column] == Complex64::ZERO,
                    "{what}"
                );
                let product: Complex64 = (0..n).map(|k| a[row + n * k] * vector[k]).sum();
                let residual = (product - own[column] * vector[row]).norm();
                assert!(
                    residual <= 32.0 * n as f64 * D::EPS * scale,
                    "{what}: sector {charge}, column {column}: {residual:e}"
                );
            }
            let norm = vector.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() <= 64.0 * D::EPS, "{what}: norm {norm}");
            let largest = vector.iter().map(|x| x.norm()).fold(0.0, f64::max);
            assert!(
                vector
                    .iter()
                    .any(|x| x.norm() >= largest * (1.0 - 8.0 * D::EPS)
                        && x.im.abs() <= 8.0 * D::EPS
                        && x.re > 0.0),
                "{what}: sector {charge}, column {column} has no real positive pivot"
            );
        }
    }
}

fn place<D: EigPayload>(factors: &Factors<D>) -> [Host<D::Eig>; 2] {
    let host = &mut CpuEngine::serial();
    [&factors.d, &factors.v].map(|factor| factor.place(host).unwrap())
}

/// The members of one stack, then each as a tensor of its own.
fn gate<D: EigPayload>(cuda: &mut CudaEngine, members: &[[Vec<Part>; 3]], near: f64) {
    let host = &mut CpuEngine::serial();
    let inputs: Vec<Host<D>> = members.iter().map(tensor).collect();
    let stack = StackedTensor::pack(&inputs).unwrap().place(cuda).unwrap();
    let before = cuda_transfer_stats().solver_calls;
    let Eig { d, v } = stack.eig_full(cuda, &[0], &[1]).unwrap();
    let solves = cuda_transfer_stats().solver_calls - before;
    assert_eq!(solves, 3 * members.len() as u64, "one per block and member");
    let spectra = stack.eig_vals(cuda, &[0], &[1]).unwrap();
    let [d, v] = [d, v].map(|factor| factor.place(host).unwrap());
    for (member, (input, sectors)) in inputs.iter().zip(members).enumerate() {
        let own = |x: &symtn::SectorSpectrum<_, Complex64>| {
            let n = x.values.len() / members.len();
            x.values[member * n..][..n].to_vec()
        };
        let what = format!("{} member {member}", D::NAME);
        let (d, v) = (
            d.member(host, member).unwrap(),
            v.member(host, member).unwrap(),
        );
        let values: Vec<_> = spectra.iter().map(own).collect();
        check(&what, input, sectors, (&d, &v), &values, near);

        let device = input.place(cuda).unwrap();
        let [d, v] = place::<D>(&device.eig_full(cuda, &[0], &[1]).unwrap());
        let values = device.eig_vals(cuda, &[0], &[1]).unwrap();
        let values: Vec<_> = values.into_iter().map(|x| x.values).collect();
        let what = format!("{} tensor {member}", D::NAME);
        check(&what, input, sectors, (&d, &v), &values, near);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_member_has_its_own_spectrum_and_eigenvectors() {
    let cuda = &mut cuda_engine();
    for count in [1, 3] {
        let members: Vec<_> = (0..count).map(separated).collect();
        gate::<f32>(cuda, &members, 1e-3);
        gate::<f64>(cuda, &members, 1e-11);
        gate::<Complex32>(cuda, &members, 1e-3);
        gate::<Complex64>(cuda, &members, 1e-11);
    }
}

/// A magnitude cut at 2.6 keeps the largest eigenpairs of each member, a
/// conjugate pair whole, and the common bond has the states of both members.
/// Over `eig_full` the cut downloads the diagonal of `d` once.
fn check_truncation<D: EigPayload>(cuda: &mut CudaEngine, near: f64) {
    let host = &mut CpuEngine::serial();
    let members = [separated(0), separated(1)];
    let inputs: Vec<Host<D>> = members.iter().map(tensor).collect();
    let cut = Truncation::absolute_cutoff(2.6);
    let scale = factor::<D>().norm();
    // `t v = v d` on every kept eigenpair, whose values are `want`.
    let pairs = |what: &str, t: &Host<D>, d: &Host<D::Eig>, v: &Host<D::Eig>, want: &[Vec<_>]| {
        let (t, d, v) = (wide(t), wide(d), wide(v));
        assert_eq!([d.len(), v.len()], [want.len(); 2], "{what}: sectors");
        for (((sector, k, d), (_, _, v)), want) in d.iter().zip(&v).zip(want) {
            let (_, n, a) = t.iter().find(|(s, ..)| s == sector).unwrap();
            assert_eq!(*k, want.len(), "{what}: kept states");
            let norm = a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
            for column in 0..*k {
                let (value, want): (Complex64, Complex64) = (d[column * (k + 1)], want[column]);
                assert!((value - want).norm() <= near, "{what}: {value} vs {want}");
                let vector = &v[n * column..][..*n];
                for row in 0..*n {
                    let product: Complex64 = (0..*n).map(|j| a[row + n * j] * vector[j]).sum();
                    let residual = (product - value * vector[row]).norm();
                    assert!(
                        residual <= 32.0 * *n as f64 * D::EPS * norm,
                        "{what}: residual"
                    );
                }
            }
        }
    };
    let spectra = |member: usize| [0, 1].map(|c: usize| spectrum::<D>(&members[member][c]));
    let large = |values: Vec<Complex64>| -> Vec<Complex64> {
        values.into_iter().filter(|x| x.norm() > 2.6).collect()
    };

    let device = inputs[0].place(cuda).unwrap();
    let before = cuda_transfer_stats();
    let _ = device.eig_full(cuda, &[0], &[1]).unwrap();
    let middle = cuda_transfer_stats();
    let (factors, kept) = device.eig_trunc(cuda, &[0], &[1], &cut).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(
        after.d2h_calls - middle.d2h_calls,
        middle.d2h_calls - before.d2h_calls + 1
    );
    assert_eq!(
        after.d2h_bytes - middle.d2h_bytes,
        middle.d2h_bytes - before.d2h_bytes + (9 * std::mem::size_of::<D::Eig>()) as u64
    );
    let [d, v] = place::<D>(&factors);
    pairs(D::NAME, &inputs[0], &d, &v, &spectra(0).map(large));
    // Discarded: `1 ± 2i`, `-2 ± i` and `0.5`.
    assert!((kept.error - scale * 20.25_f64.sqrt()).abs() <= near);

    let stack = StackedTensor::pack(&inputs).unwrap().place(cuda).unwrap();
    let (Eig { d, v }, kept) = stack.eig_trunc(cuda, &[0], &[1], &cut).unwrap();
    let [d, v] = [d, v].map(|factor| factor.place(host).unwrap());
    for (member, input) in inputs.iter().enumerate() {
        let what = format!("{} member {member}", D::NAME);
        let d = d.member(host, member).unwrap();
        let v = v.member(host, member).unwrap();
        // `1 ± 3i` of member 1 puts all of sector 0 on the common bond.
        let [zero, one] = spectra(member);
        pairs(&what, input, &d, &v, &[zero, large(one)]);
    }
    for (error, discarded) in kept.errors.iter().zip([10.25_f64, 10.25]) {
        assert!((error - scale * discarded.sqrt()).abs() <= near);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn truncation_keeps_the_largest_eigenpairs() {
    let cuda = &mut cuda_engine();
    check_truncation::<f32>(cuda, 1e-3);
    check_truncation::<f64>(cuda, 1e-11);
    check_truncation::<Complex32>(cuda, 1e-3);
    check_truncation::<Complex64>(cuda, 1e-11);
}

/// A Jordan block of order 3 moves its eigenvalue by about the cube root of the
/// rounding error; the block still has a small residual in every column.
///
/// `Xgeev` may refuse a block with a repeated eigenvalue with
/// `NumericalFailure`, which is legal: that these succeed was observed on
/// cuSOLVER 11.7.1.2, and a library on which one is refused needs another
/// fixture, not a fix.
#[test]
#[ignore = "requires a real CUDA device"]
fn defective_and_zero_blocks_have_eigenvectors_too() {
    let cuda = &mut cuda_engine();
    let members = [
        [
            vec![Real(2.0); 3],
            vec![Real(0.0), Real(1.0)],
            vec![Real(0.0)],
        ],
        [
            vec![Real(1.0), Real(1.0), Real(4.0)],
            vec![Real(0.0); 2],
            vec![Real(3.0)],
        ],
    ];
    gate::<f32>(cuda, &members, 0.1);
    gate::<f64>(cuda, &members, 1e-3);
    gate::<Complex32>(cuda, &members, 0.1);
    gate::<Complex64>(cuda, &members, 1e-3);
}

/// A refused call submits no solve, and the engine takes the next call.
#[test]
#[ignore = "requires a real CUDA device"]
fn a_refused_call_leaves_the_engine_usable() {
    let (host, cuda) = (&mut CpuEngine::serial(), &mut cuda_engine());
    let good = tensor::<f64>(&separated(0));
    let bad = good.scale(host, f64::NAN).unwrap();
    let device = bad.place(cuda).unwrap();
    let stack = StackedTensor::pack(&[&good, &bad]).unwrap();
    let stack = stack.place(cuda).unwrap();
    let adjoint = good.place(cuda).unwrap().adjoint(cuda).unwrap();
    let eager = bad.eig_full(host, &[0], &[1]).err();
    let before = cuda_transfer_stats().solver_calls;
    assert_eq!(device.eig_full(cuda, &[0], &[1]).err(), eager);
    assert_eq!(device.eig_vals(cuda, &[0], &[1]).err(), eager);
    let refused = stack.eig_full(cuda, &[0], &[1]).err();
    assert!(
        matches!(&refused, Some(BatchError::Operation(error)) if Some(error) == eager.as_ref())
    );
    let refused = [
        adjoint.eig_full(cuda, &[0], &[1]).err(),
        adjoint.eig_vals(cuda, &[0], &[1]).err(),
    ];
    for refused in refused {
        assert!(
            matches!(refused, Some(Error::UnsupportedOnDevice(_))),
            "{refused:?}"
        );
    }
    assert_eq!(cuda_transfer_stats().solver_calls, before);
    gate::<f64>(cuda, &[separated(1)], 1e-11);

    let empty = u1_leg(&[]);
    let empty: Host<f64> = Tensor::zeros(host, [&empty], [&empty]).unwrap();
    let empty = empty.place(cuda).unwrap();
    assert!(empty.eig_vals(cuda, &[0], &[1]).unwrap().is_empty());
    empty.eig_full(cuda, &[0], &[1]).unwrap();
}
